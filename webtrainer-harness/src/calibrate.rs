//! Prediction versus measurement: the signed error per run, and the calibration summary per (substrate, hardware) cell.
//!
//! The statistics and the refit rule are tcofold's (`tcofold::calibration`), not a second implementation: an error is
//! `E = predicted - actual` (positive means the prediction was too high), a cell is a `FamilyCalibration`, nothing is
//! said below `MIN_SAMPLE` outcomes ("no one-sale refits"), and a re-fit is suggested only when `|bias|` exceeds the
//! confidence half-width `1.96 * mae / sqrt(n)`, via `tcofold::calibration::refit_decision`. This module adds the extension
//! the owner asked for: the same ledger concept over time, dollars and energy, and a coverage figure for the stated band.
//!
//! Caveat that no number here removes: the runs of one arm differ only in seed, so they are not independent samples.
//! `n` counts runs; the number of distinct arms in the cell is printed beside it.

use crate::perf::render::confidence;
use crate::record::RunRecord;
use cost_estimate::Estimate;
use tcofold::calibration::{refit_decision, FamilyCalibration, Refit, MIN_SAMPLE};

/// What one run says about one quantity: the prediction with its band, and the measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obs {
    pub predicted: f64,
    pub lo: f64,
    pub hi: f64,
    pub actual: f64,
}

impl Obs {
    /// `predicted - actual`, tcofold's sign.
    pub fn error(&self) -> f64 {
        self.predicted - self.actual
    }

    /// `(predicted - actual) / actual`; `None` when the measurement is not positive, because a ratio to zero says nothing.
    pub fn relative(&self) -> Option<f64> {
        (self.actual > 0.0).then(|| self.error() / self.actual)
    }

    /// `(actual - predicted) / predicted`: the metered-versus-estimate residual, relative to the estimate. `None` when the
    /// estimate is not positive.
    pub fn residual(&self) -> Option<f64> {
        (self.predicted > 0.0).then(|| (self.actual - self.predicted) / self.predicted)
    }

    pub fn covered(&self) -> bool {
        self.lo <= self.actual && self.actual <= self.hi
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Metric {
    Time,
    Cost,
    Energy,
}

impl Metric {
    pub fn name(self) -> &'static str {
        match self {
            Metric::Time => "time",
            Metric::Cost => "cost",
            Metric::Energy => "energy",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Metric::Time => "s",
            Metric::Cost => "minor",
            Metric::Energy => "kWh",
        }
    }
}

/// The three observations one record can give. Each is `None` when the prediction or the measurement is missing.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    pub arm: String,
    pub seed: i64,
    pub substrate: String,
    pub hardware: String,
    pub time: Option<Obs>,
    pub cost: Option<Obs>,
    pub energy: Option<Obs>,
}

/// Time is compared on the wall basis the prediction uses: predicted total seconds against measured process seconds plus
/// the startup and idle the record carries (assumed, not measured, so they cancel; the error is the run time's).
pub fn pair(r: &RunRecord) -> Option<Pair> {
    let p = r.prediction.as_ref()?;
    if r.exit_code != 0 {
        return None;
    }
    let e: &Estimate = &p.estimate;
    let time = e.total_s.map(|b| Obs { predicted: b.p50, lo: b.lo, hi: b.hi, actual: r.in_container_s + r.startup_s + r.idle_s });
    let cost = match (&e.cost, r.metered_money()) {
        (Some(c), Some(m)) if c.asset == m.asset => {
            Some(Obs { predicted: c.p50.to_f64_lossy(), lo: c.lo.to_f64_lossy(), hi: c.hi.to_f64_lossy(), actual: m.amount.to_f64_lossy() })
        }
        _ => None,
    };
    let energy = match (&e.energy, &r.energy) {
        (Some(en), Some(rec)) if rec.is_measured() => {
            let facility = rec.kwh() * r.energy_pue.unwrap_or(1.0);
            Some(Obs { predicted: en.kwh.p50, lo: en.kwh.lo, hi: en.kwh.hi, actual: facility })
        }
        _ => None,
    };
    Some(Pair {
        arm: r.arm.clone(),
        seed: r.seed,
        substrate: e.subject.substrate.clone().unwrap_or_else(|| "unknown".into()),
        hardware: e.subject.hardware_label(),
        time,
        cost,
        energy,
    })
}

#[derive(Clone, Debug)]
pub struct MetricStats {
    pub metric: Metric,
    pub n: usize,
    /// Pairs dropped because the measurement was not positive.
    pub skipped: usize,
    /// Mean of `|predicted - actual| / actual`.
    pub mape: f64,
    /// Mean of `(predicted - actual) / actual`. Positive: predictions too high.
    pub bias: f64,
    /// Share of runs whose measurement fell inside the predicted `[lo, hi]`.
    pub coverage: f64,
    /// tcofold's family record in the metric's own unit (`mae_price`/`bias_price` hold this metric's mean absolute and
    /// signed error, because that ledger's fields are named for its first use).
    pub family: FamilyCalibration,
    pub decision: Refit,
}

#[derive(Clone, Debug)]
pub struct CellReport {
    pub substrate: String,
    pub hardware: String,
    pub runs: usize,
    pub arms: usize,
    pub stats: Vec<(Metric, usize, Option<MetricStats>)>,
}

fn stats(metric: Metric, cell: &str, obs: &[Obs]) -> MetricStats {
    let usable: Vec<&Obs> = obs.iter().filter(|o| o.relative().is_some()).collect();
    let n = usable.len();
    let nf = n.max(1) as f64;
    let rel: Vec<f64> = usable.iter().filter_map(|o| o.relative()).collect();
    let e: Vec<f64> = usable.iter().map(|o| o.error()).collect();
    let family = FamilyCalibration {
        family: cell.to_string(),
        n,
        sum_e_price: e.iter().sum(),
        sum_abs_e_price: e.iter().map(|x| x.abs()).sum(),
        mae_price: e.iter().map(|x| x.abs()).sum::<f64>() / nf,
        bias_price: e.iter().sum::<f64>() / nf,
        ..FamilyCalibration::default()
    };
    MetricStats {
        metric,
        n,
        skipped: obs.len() - n,
        mape: rel.iter().map(|x| x.abs()).sum::<f64>() / nf,
        bias: rel.iter().sum::<f64>() / nf,
        coverage: usable.iter().filter(|o| o.covered()).count() as f64 / nf,
        decision: refit_decision(&family),
        family,
    }
}

/// Groups records into (substrate, hardware) cells. A metric is summarised only when the cell has at least `min_n` usable
/// observations of it, and `min_n` may not be below tcofold's `MIN_SAMPLE`.
pub fn calibrate(records: &[RunRecord], min_n: usize) -> Result<Vec<CellReport>, String> {
    if min_n < MIN_SAMPLE {
        return Err(format!("--min-n {min_n} is below the platform's MIN_SAMPLE ({MIN_SAMPLE}); a smaller sample is a one-sale refit"));
    }
    let pairs: Vec<Pair> = records.iter().filter_map(pair).collect();
    let mut cells: Vec<(String, String)> = pairs.iter().map(|p| (p.substrate.clone(), p.hardware.clone())).collect();
    cells.sort();
    cells.dedup();
    Ok(cells
        .into_iter()
        .map(|(sub, hw)| {
            let ps: Vec<&Pair> = pairs.iter().filter(|p| p.substrate == sub && p.hardware == hw).collect();
            let mut arms: Vec<&str> = ps.iter().map(|p| p.arm.as_str()).collect();
            arms.sort_unstable();
            arms.dedup();
            let label = format!("{sub}/{hw}");
            let stats_for = |m: Metric, get: fn(&Pair) -> Option<Obs>| {
                let obs: Vec<Obs> = ps.iter().filter_map(|p| get(p)).collect();
                let present = obs.len();
                let s = (present >= min_n).then(|| stats(m, &label, &obs)).filter(|s| s.n >= min_n);
                (m, present, s)
            };
            CellReport {
                substrate: sub.clone(),
                hardware: hw.clone(),
                runs: ps.len(),
                arms: arms.len(),
                stats: vec![
                    stats_for(Metric::Time, |p| p.time),
                    stats_for(Metric::Cost, |p| p.cost),
                    stats_for(Metric::Energy, |p| p.energy),
                ],
            }
        })
        .collect())
}

fn decision_text(d: &Refit, unit: &str) -> String {
    match d {
        Refit::NotReady { n } => format!("not ready (n={n})"),
        Refit::NoChange { reason } => format!("no change: {reason}"),
        Refit::Refit { suggested_shift, n } => format!("refit suggested: shift predictions by {suggested_shift:+.2} {unit} (n={n})"),
    }
}

pub fn render_calibration(cells: &[CellReport], total_records: usize, min_n: usize) -> String {
    let with_pred = cells.iter().map(|c| c.runs).sum::<usize>();
    let mut out = format!(
        "calibration: {total_records} record(s), {with_pred} with a frozen prediction and a successful run; need n >= {min_n} per cell and metric (tcofold MIN_SAMPLE is {MIN_SAMPLE})\nerror = predicted - actual (positive: the prediction was too high); mape and bias are relative to the measurement\n"
    );
    if cells.is_empty() {
        out.push_str("no cells: no record carries both a frozen prediction and a measurement\n");
        return out;
    }
    for c in cells {
        out.push_str(&format!(
            "\ncell {}/{}   runs {}   distinct arms {} (runs of one arm are not independent samples)\n",
            c.substrate, c.hardware, c.runs, c.arms
        ));
        for (m, present, s) in &c.stats {
            if *present == 0 {
                continue;
            }
            match s {
                None => out.push_str(&format!("  {:<7} insufficient evidence (n={present})\n", m.name())),
                Some(s) => out.push_str(&format!(
                    "  {:<7} n={:<4} mape {:>6.1}%   bias {:>+7.1}%   coverage {:>4.0}%   {}{}\n",
                    m.name(),
                    s.n,
                    s.mape * 100.0,
                    s.bias * 100.0,
                    s.coverage * 100.0,
                    decision_text(&s.decision, m.unit()),
                    if s.skipped > 0 { format!("   ({} skipped: non-positive measurement)", s.skipped) } else { String::new() },
                )),
            }
        }
    }
    out
}

fn money_units(m: f64, scale: f64) -> f64 {
    m / scale
}

/// One line per record that carries a frozen prediction: the prediction, the measurement and the signed error, for time,
/// cost and energy where both exist. `files` are the digests of the `.pred` files found beside the records.
pub fn render_prediction_report(records: &[RunRecord], files: &[(String, i64, String)]) -> String {
    let mut out = String::new();
    for r in records {
        let Some(p) = &r.prediction else {
            out.push_str(&format!("{} seed {}: no frozen prediction (schema {})\n", r.arm, r.seed, r.schema));
            continue;
        };
        let digest = p.digest().unwrap_or_default();
        let order = if p.frozen_at.as_str() <= r.started_at.as_str() {
            "frozen before the run"
        } else {
            "FROZEN AFTER THE RUN STARTED: do not trust"
        };
        let file = if files.iter().any(|(a, s, d)| *a == r.arm && *s == r.seed && *d == digest) {
            "pred file matches"
        } else {
            "no matching .pred file"
        };
        out.push_str(&format!(
            "{} seed {}: prediction {} at {} ({order}; {file}) confidence {}{}\n",
            r.arm,
            r.seed,
            &digest[..12.min(digest.len())],
            p.frozen_at,
            confidence(&p.estimate.provenance.fidelity),
            if p.estimate.tainted() { "   SYNTHETIC inputs: " } else { "" }
        ));
        if p.estimate.tainted() {
            out.push_str(&format!("      synthetic: {}\n", p.estimate.provenance.synthetic.join("; ")));
        }
        let Some(pr) = pair(r) else {
            out.push_str("      run failed or has nothing to compare\n");
            continue;
        };
        let line = |name: &str, o: &Obs, unit: &str, scale: f64| {
            format!(
                "      {name:<7} predicted {:.4} [{:.4}, {:.4}] {unit}   measured {:.4} {unit}   error {:+.4} ({})   residual (metered - estimate) {:+.4} ({})   {}\n",
                money_units(o.predicted, scale),
                money_units(o.lo, scale),
                money_units(o.hi, scale),
                money_units(o.actual, scale),
                money_units(o.error(), scale),
                o.relative().map_or("n/a".to_string(), |x| format!("{:+.1}%", x * 100.0)),
                money_units(-o.error(), scale),
                o.residual().map_or("n/a".to_string(), |x| format!("{:+.1}%", x * 100.0)),
                if o.covered() { "inside band" } else { "OUTSIDE band" }
            )
        };
        if let Some(o) = &pr.time {
            out.push_str(&line("time", o, "s", 1.0));
        }
        if let (Some(o), Some(c)) = (&pr.cost, &p.estimate.cost) {
            out.push_str(&line("cost", o, c.asset.code(), c.asset.unit_f64()));
        }
        if let Some(o) = &pr.energy {
            out.push_str(&line("energy", o, "kWh", 1.0));
        }
        match &r.energy {
            Some(e) if e.is_measured() => out.push_str(&format!(
                "      actuals: Measured (clock for time; meter {} covering {:?} for energy)\n",
                e.method, e.coverage
            )),
            Some(e) => out.push_str(&format!(
                "      actuals: Measured clock for time; the arm printed energy method '{}', which is not a meter reading, so energy stays unmeasured\n",
                e.method
            )),
            None => out.push_str("      actuals: Measured clock for time; no energy meter reading\n"),
        }
        if pr.time.is_none() && pr.cost.is_none() && pr.energy.is_none() {
            out.push_str("      nothing to compare (the estimate or the measurement is unknown)\n");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{operation_id, Prediction};
    use cost_estimate::{Asset, Band, CostBand, EnergyRecord, Minor, Money};

    /// A record whose prediction said `pred_s` seconds and `pred_cost` micro-USD (band +-10%), and which measured
    /// `meas_s` seconds and `meas_cost` micro-USD.
    fn rec(arm: &str, seed: i64, pred_s: f64, meas_s: f64, pred_cost: i128, meas_cost: i128) -> RunRecord {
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
        let a = Asset::usd_micro();
        est.cost =
            Some(CostBand::new(a.clone(), Minor::new(pred_cost * 9 / 10), Minor::new(pred_cost), Minor::new(pred_cost * 11 / 10)).unwrap());
        let mut r = RunRecord::v2("j", arm, "gradient", seed);
        r.started_at = "2026-10-24T00:00:10.000000Z".into();
        r.in_container_s = meas_s;
        r.client_elapsed_s = meas_s;
        r.operation_id = Some(operation_id("j", arm, seed, None));
        r.prediction = Some(Prediction { estimate: est, frozen_at: "2026-10-24T00:00:00.000000Z".into() });
        r.set_metered(Some(Money { asset: a, amount: Minor::new(meas_cost) }));
        r.seal("log")
    }

    fn many(n: usize, bias: f64) -> Vec<RunRecord> {
        (0..n)
            .map(|i| rec(&format!("arm{}", i % 3), i as i64, 100.0, 100.0 * (1.0 - bias) + (i % 2) as f64, 1_000_000, 1_000_000))
            .collect()
    }

    #[test]
    fn signed_error_follows_tcofolds_convention() {
        let o = Obs { predicted: 120.0, lo: 100.0, hi: 130.0, actual: 100.0 };
        assert_eq!(o.error(), 20.0, "predicted - actual: too high is positive");
        assert_eq!(o.relative(), Some(0.2));
        assert!(o.covered());
        assert!(!Obs { predicted: 1.0, lo: 1.0, hi: 1.0, actual: 2.0 }.covered());
        assert_eq!(Obs { predicted: 1.0, lo: 1.0, hi: 1.0, actual: 0.0 }.relative(), None, "no ratio to a zero measurement");
    }

    #[test]
    fn below_the_minimum_no_accuracy_claim_is_printed() {
        let recs = many(MIN_SAMPLE - 1, 0.0);
        let cells = calibrate(&recs, MIN_SAMPLE).unwrap();
        let text = render_calibration(&cells, recs.len(), MIN_SAMPLE);
        assert!(text.contains(&format!("insufficient evidence (n={})", MIN_SAMPLE - 1)), "{text}");
        assert!(
            text.lines().filter(|l| l.starts_with("  ")).all(|l| l.contains("insufficient evidence") && !l.contains('%')),
            "no number may appear below the minimum:\n{text}"
        );
        assert!(cells[0].stats.iter().all(|(_, _, s)| s.is_none()));
    }

    #[test]
    fn at_the_minimum_the_numbers_appear_and_match_a_hand_computation() {
        // 8 runs: predicted 100 s; measured 80 s for four and 100 s for four. rel errors: +0.25 (x4) and 0 (x4).
        let mut recs = Vec::new();
        for i in 0..8 {
            recs.push(rec(&format!("a{}", i % 2), i, 100.0, if i < 4 { 80.0 } else { 100.0 }, 1_000_000, 1_000_000));
        }
        let cells = calibrate(&recs, MIN_SAMPLE).unwrap();
        let s = cells[0].stats[0].2.as_ref().expect("time stats at n = 8");
        assert_eq!(s.n, 8);
        assert!((s.mape - 0.125).abs() < 1e-12 && (s.bias - 0.125).abs() < 1e-12);
        assert!((s.coverage - 0.5).abs() < 1e-12, "100 s is inside [90, 110]; 80 s is not");
        // tcofold's own arithmetic on the same ledger: mae 10, bias +10, half-width 1.96*10/sqrt(8) = 6.93 < 10 -> refit.
        assert!((s.family.mae_price - 10.0).abs() < 1e-12 && (s.family.bias_price - 10.0).abs() < 1e-12);
        match &s.decision {
            Refit::Refit { suggested_shift, n } => assert_eq!((*suggested_shift, *n), (-10.0, 8)),
            other => panic!("{other:?}"),
        }
        let text = render_calibration(&cells, recs.len(), MIN_SAMPLE);
        assert!(text.contains("mape   12.5%") && text.contains("bias   +12.5%") && text.contains("refit suggested"), "{text}");
        // The cost metric was measured exactly as predicted: tcofold says no change.
        let c = cells[0].stats[1].2.as_ref().unwrap();
        assert_eq!((c.mape, c.bias), (0.0, 0.0));
        assert!(matches!(c.decision, Refit::NoChange { .. }));
    }

    #[test]
    fn a_stricter_minimum_is_honoured_and_a_laxer_one_is_refused() {
        let recs = many(10, 0.0);
        let cells = calibrate(&recs, 20).unwrap();
        assert!(cells[0].stats[0].2.is_none(), "10 runs are not 20");
        assert!(render_calibration(&cells, 10, 20).contains("insufficient evidence (n=10)"));
        assert!(calibrate(&recs, MIN_SAMPLE - 1).unwrap_err().contains("one-sale refit"));
        assert!(calibrate(&many(30, 0.0), 20).unwrap()[0].stats[0].2.is_some());
    }

    #[test]
    fn failed_runs_and_records_without_a_prediction_do_not_count() {
        let mut recs = many(8, 0.0);
        recs[0].exit_code = 1;
        let cells = calibrate(&recs, MIN_SAMPLE).unwrap();
        assert!(cells[0].stats[0].2.is_none(), "7 usable runs are below 8");
        recs.push(crate::record::tests::sample("old", "fold", 0, 5.0, Some(0.1), 2.0));
        assert_eq!(calibrate(&recs, MIN_SAMPLE).unwrap()[0].runs, 7, "a record with no prediction is not a data point");
    }

    #[test]
    fn cells_are_keyed_by_substrate_and_hardware() {
        let mut recs = many(8, 0.0);
        for r in recs.iter_mut().take(4) {
            let mut p = r.prediction.clone().unwrap();
            p.estimate.subject.substrate = Some("serverless".into());
            r.prediction = Some(p);
        }
        let cells = calibrate(&recs, MIN_SAMPLE).unwrap();
        assert_eq!(cells.len(), 2);
        assert_eq!((cells[0].substrate.as_str(), cells[0].hardware.as_str()), ("rental", "H100x1"));
        assert_eq!(cells[1].substrate, "serverless");
    }

    #[test]
    fn energy_is_compared_when_both_sides_exist_with_the_pue_applied() {
        let mut r = rec("a", 0, 100.0, 100.0, 1, 1);
        let mut p = r.prediction.clone().unwrap();
        p.estimate.energy = Some(cost_estimate::Energy {
            kwh: Band::new(0.8, 1.0, 1.2).unwrap(),
            kg_co2e: None,
            basis: cost_estimate::EnergyBasis::Modelled,
        });
        r.prediction = Some(p);
        r.energy = Some(EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 100.0, 0.5 * 3.6e6).unwrap());
        r.energy_pue = Some(1.5);
        let o = pair(&r).unwrap().energy.unwrap();
        assert!((o.actual - 0.75).abs() < 1e-12 && (o.error() - 0.25).abs() < 1e-12);
        r.energy = None;
        assert!(pair(&r).unwrap().energy.is_none());
    }

    #[test]
    fn the_prediction_report_shows_signed_error_order_and_synthetic_labels() {
        let mut r = rec("a", 0, 100.0, 120.0, 1_000_000, 1_100_000);
        let mut p = r.prediction.clone().unwrap();
        p.estimate.provenance.synthetic = vec!["spot preemption assumption".into()];
        r.prediction = Some(p.clone());
        let r = r.seal("log");
        let files = vec![("a".to_string(), 0, p.digest().unwrap())];
        let text = render_prediction_report(std::slice::from_ref(&r), &files);
        assert!(text.contains("frozen before the run") && text.contains("pred file matches"), "{text}");
        assert!(text.contains("time") && text.contains("error -20.0000 (-16.7%)") && text.contains("OUTSIDE band"), "{text}");
        assert!(text.contains("cost") && text.contains("USD"), "{text}");
        assert!(text.contains("SYNTHETIC inputs") && text.contains("spot preemption assumption"));
        let mut late = r.clone();
        late.started_at = "2026-10-23T00:00:00.000000Z".into();
        assert!(render_prediction_report(&[late], &[]).contains("FROZEN AFTER THE RUN STARTED"));
        assert!(
            render_prediction_report(&[crate::record::tests::sample("o", "fold", 0, 1.0, None, 1.0)], &[]).contains("no frozen prediction")
        );
    }
}
