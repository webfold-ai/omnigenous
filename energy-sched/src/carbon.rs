//! Chase: carbon-intensity-aware GPU power-limit control and the lightweight next-window carbon-intensity forecaster.
//!
//! Chase (Yang, Meng, Chung, Chowdhury, "Chasing Low-Carbon Electricity for Practical and Sustainable DNN Training",
//! ICLR 2023 Tackling Climate Change with ML workshop, arXiv:2303.02508), read in full:
//! - Section 3.1, Eq. 1 and Eq. 2: `CI(t) = f(sin_time(t), cos_time(t), CI(t-1))` with `sin_time(t) = sin(2 pi t / T)`,
//!   fitted on the day of history before the job starts ([`Forecaster`]).
//! - Section 3.2, Eq. 3 to Eq. 6: `CTA = TTA x AvgPower x AvgCarbonIntensity`; the cost
//!   `eta CTA + (1 - eta) MaxPower MaxCarbonIntensity TTA`; per period, choose the power limit `p` minimising
//!   `[eta AvgPower(p) CI(t) + (1 - eta) MaxPower MaxCI] / Throughput(p)` ([`period_cost`], [`choose_power_limit`]).
//! - Section 4: the regression is evaluated by MAPE ([`mape`]); the training experiment (ResNet-50 on ImageNet, one A40,
//!   `MaxPower` 300 W, `MaxCI` 750 gCO2/kWh) reports 13.6% less carbon for 2.5% more time ([`paper`]).
//!
//! There is no public Chase code (github.com/ml-energy/chase does not exist or is private as of 2026-10-24), so this is
//! written from the paper's equations only. NOT reproduced: the paper's best forecaster is Support Vector Regression
//! (MAPE 0.94% against 1.57% for linear regression, Table 1); this module implements the linear model, the same
//! functional form with ordinary least squares, because SVR needs a solver the paper does not specify. The 13.6% / 2.5%
//! training result cannot be reproduced without the paper's power/throughput profile and WattTime trace (neither is
//! published); [`compare`] computes the same two metrics for any profile and trace you supply.
//!
//! The paper's Eq. 6 states the cost per sample with `Throughput(p)` in the denominator and `AvgPower(p) CI(t)` in
//! `W x g/kWh`; the unit factor `1/3.6e6` that turns joules x g/kWh into grams is a constant on both terms' scale and does not
//! move the argmin, so [`period_cost`] returns the paper's quantity unscaled and [`grams_co2`] does the unit conversion.

use crate::Res;

/// Numbers published in the paper (page and table cited), for reference and for the tests that tie to them.
pub mod paper {
    /// Section 4.2: `MaxPower`, the A40's highest power limit, in watts.
    pub const A40_MAX_POWER_W: f64 = 300.0;
    /// Section 4.2: `MaxCarbonIntensity`, the maximum observed in the 24 hours before the job, gCO2/kWh.
    pub const MAX_CARBON_INTENSITY_G_PER_KWH: f64 = 750.0;
    /// Section 4.1: 30-minute steps, 552 points, the first 24 h (48 points) used to fit.
    pub const STEP_MINUTES: u32 = 30;
    pub const STEPS_PER_DAY: usize = 48;
    /// Table 1: forecast model MAPE in percent on 504 held-out points (Central US, WattTime, 2023-01-15 to 2023-01-27).
    pub const TABLE_1_MAPE_PERCENT: [(&str, f64); 5] = [
        ("Support Vector Regression", 0.94),
        ("Linear Regression", 1.57),
        ("GradientBoosting", 2.23),
        ("AdaBoost", 2.51),
        ("Random Forest", 1.76),
    ];
    /// Section 4.2 / Figure 2: carbon reduction and training-time increase of Chase against normal training.
    pub const REPORTED_CARBON_REDUCTION_PERCENT: f64 = 13.6;
    pub const REPORTED_TIME_INCREASE_PERCENT: f64 = 2.5;
}

/// `gCO2 = joules / 3.6e6 (kWh per joule) x gCO2/kWh`.
pub fn grams_co2(joules: f64, g_per_kwh: f64) -> f64 {
    joules / 3.6e6 * g_per_kwh
}

/// One profiled GPU power limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerPoint {
    /// The limit that was set, watts.
    pub limit_w: f64,
    /// Training throughput at that limit, samples per second.
    pub throughput: f64,
    /// Measured average power at that limit, watts.
    pub avg_power_w: f64,
}

impl PowerPoint {
    pub fn energy_per_sample_j(&self) -> f64 {
        self.avg_power_w / self.throughput
    }
}

/// `Throughput(p)` and `AvgPower(p)` for every allowed limit `p` in `P` (profiled once when the job arrives).
#[derive(Clone, Debug, PartialEq)]
pub struct PowerProfile {
    /// Sorted by `limit_w`, ascending; limits are distinct.
    pub points: Vec<PowerPoint>,
}

impl PowerProfile {
    pub fn new(mut points: Vec<PowerPoint>) -> Res<PowerProfile> {
        if points.is_empty() {
            return Err("power profile: no points".into());
        }
        for p in &points {
            if !(p.limit_w.is_finite()
                && p.limit_w > 0.0
                && p.throughput.is_finite()
                && p.throughput > 0.0
                && p.avg_power_w.is_finite()
                && p.avg_power_w > 0.0)
            {
                return Err(format!("power profile: limit, throughput and avg power must be finite and > 0, got {p:?}"));
            }
        }
        points.sort_by(|a, b| a.limit_w.partial_cmp(&b.limit_w).unwrap());
        if points.windows(2).any(|w| w[0].limit_w == w[1].limit_w) {
            return Err("power profile: duplicate power limit".into());
        }
        Ok(PowerProfile { points })
    }

    /// The default (maximum) limit: what "normal training" runs at.
    pub fn max_point(&self) -> &PowerPoint {
        &self.points[self.points.len() - 1]
    }
}

/// Eq. 6 for one limit: `[eta AvgPower(p) CI + (1 - eta) MaxPower MaxCI] / Throughput(p)`.
pub fn period_cost(p: &PowerPoint, eta: f64, ci: f64, max_power_w: f64, max_ci: f64) -> f64 {
    (eta * p.avg_power_w * ci + (1.0 - eta) * max_power_w * max_ci) / p.throughput
}

/// The limit minimising Eq. 6. Ties go to higher throughput, then to the lower limit, so the choice is deterministic.
pub fn choose_power_limit(profile: &PowerProfile, eta: f64, ci: f64, max_power_w: f64, max_ci: f64) -> Res<&PowerPoint> {
    if !(0.0..=1.0).contains(&eta) || !eta.is_finite() {
        return Err(format!("eta must be in [0, 1], got {eta}"));
    }
    if !(ci.is_finite() && ci >= 0.0 && max_power_w.is_finite() && max_power_w > 0.0 && max_ci.is_finite() && max_ci > 0.0) {
        return Err("carbon intensity must be finite >= 0 and MaxPower, MaxCI finite > 0".into());
    }
    let mut best: Option<(&PowerPoint, f64)> = None;
    for p in &profile.points {
        let c = period_cost(p, eta, ci, max_power_w, max_ci);
        let better = match best {
            None => true,
            Some((b, bc)) => c < bc || (c == bc && p.throughput > b.throughput),
        };
        if better {
            best = Some((p, c));
        }
    }
    Ok(best.expect("non-empty profile").0)
}

/// Linear regression on `[sin_time(t), cos_time(t), CI(t-1), 1]` (Eq. 1 and 2) fitted by ridge-stabilised least squares.
#[derive(Clone, Debug, PartialEq)]
pub struct Forecaster {
    /// Steps per day, `T` in Eq. 2.
    pub period: usize,
    /// Coefficients of `sin_time`, `cos_time`, `CI(t-1)` and the intercept.
    pub coef: [f64; 4],
}

fn features(t: usize, period: usize, prev: f64) -> [f64; 4] {
    let a = 2.0 * std::f64::consts::PI * (t % period) as f64 / period as f64;
    [a.sin(), a.cos(), prev, 1.0]
}

/// Solves the 4x4 system by Gaussian elimination with partial pivoting.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let piv = (col..4).max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())?;
        if a[piv][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..4 {
            let k = a[r][col] / a[col][col];
            let pivot_row = a[col];
            for (dst, src) in a[r].iter_mut().zip(pivot_row).skip(col) {
                *dst -= k * src;
            }
            b[r] -= k * b[col];
        }
    }
    let mut x = [0.0; 4];
    for i in (0..4).rev() {
        let s: f64 = (i + 1..4).map(|j| a[i][j] * x[j]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    Some(x)
}

impl Forecaster {
    /// Fits on `history`, whose first element is time step `t0` (so `sin_time` uses `t0 + i`). Needs at least 6 points
    /// (5 equations for 4 coefficients is the least that over-determines the fit).
    pub fn fit(history: &[f64], period: usize, t0: usize) -> Res<Forecaster> {
        if period < 2 {
            return Err("forecaster: period must be >= 2 steps".into());
        }
        if history.len() < 6 {
            return Err(format!("forecaster: need at least 6 history points, got {}", history.len()));
        }
        if history.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err("forecaster: carbon intensity must be finite and >= 0".into());
        }
        let mut ata = [[0.0; 4]; 4];
        let mut atb = [0.0; 4];
        for i in 1..history.len() {
            let x = features(t0 + i, period, history[i - 1]);
            for r in 0..4 {
                for c in 0..4 {
                    ata[r][c] += x[r] * x[c];
                }
                atb[r] += x[r] * history[i];
            }
        }
        let trace: f64 = (0..4).map(|i| ata[i][i]).sum();
        for (i, row) in ata.iter_mut().enumerate() {
            row[i] += 1e-12 * trace; // keeps a constant history solvable without moving a well-posed fit
        }
        let coef = solve4(ata, atb).ok_or("forecaster: singular system")?;
        Ok(Forecaster { period, coef })
    }

    /// Prediction for step `t` given the observed intensity at `t - 1`, never below zero.
    pub fn predict(&self, t: usize, prev: f64) -> f64 {
        let x = features(t, self.period, prev);
        (0..4).map(|i| self.coef[i] * x[i]).sum::<f64>().max(0.0)
    }
}

/// Mean absolute percentage error in percent, over the pairs where `actual > 0`.
pub fn mape(actual: &[f64], predicted: &[f64]) -> Res<f64> {
    if actual.len() != predicted.len() || actual.is_empty() {
        return Err("mape: need two non-empty series of equal length".into());
    }
    let mut sum = 0.0;
    let mut n = 0usize;
    for (a, p) in actual.iter().zip(predicted) {
        if *a > 0.0 {
            sum += ((a - p) / a).abs();
            n += 1;
        }
    }
    if n == 0 {
        return Err("mape: every actual value is zero".into());
    }
    Ok(100.0 * sum / n as f64)
}

/// One-step-ahead predictions for `series[1..]`, each from the actual previous value (how the controller uses it).
pub fn one_step_forecasts(model: &Forecaster, series: &[f64], t0: usize) -> Vec<f64> {
    (1..series.len()).map(|i| model.predict(t0 + i, series[i - 1])).collect()
}

/// The persistence baseline: predict the previous value.
pub fn persistence_forecasts(series: &[f64]) -> Vec<f64> {
    series[..series.len().saturating_sub(1)].to_vec()
}

#[derive(Clone, Copy, Debug)]
pub struct ChaseConfig {
    /// `eta` in `[0, 1]`: 1 weighs carbon only, 0 weighs time only.
    pub eta: f64,
    pub max_power_w: f64,
    pub max_ci: f64,
    /// Seconds between forecasts and limit changes.
    pub period_s: f64,
    /// Work to do, in samples.
    pub total_samples: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PeriodRecord {
    pub index: usize,
    pub ci_forecast: f64,
    pub ci_actual: f64,
    pub limit_w: f64,
    pub seconds: f64,
    pub samples: f64,
    pub energy_j: f64,
    pub grams_co2: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChaseRun {
    pub periods: Vec<PeriodRecord>,
    pub total_seconds: f64,
    pub total_energy_j: f64,
    pub total_grams_co2: f64,
}

fn simulate(cfg: &ChaseConfig, actual: &[f64], mut pick: impl FnMut(usize, f64) -> Res<(f64, PowerPoint)>) -> Res<ChaseRun> {
    if !(cfg.period_s.is_finite() && cfg.period_s > 0.0 && cfg.total_samples.is_finite() && cfg.total_samples > 0.0) {
        return Err("chase: period_s and total_samples must be finite and > 0".into());
    }
    let mut left = cfg.total_samples;
    let mut periods = Vec::new();
    let (mut secs, mut joules, mut grams) = (0.0, 0.0, 0.0);
    for (i, &ci) in actual.iter().enumerate() {
        if left <= 0.0 {
            break;
        }
        let (forecast, p) = pick(i, ci)?;
        let full = p.throughput * cfg.period_s;
        let (dt, samples) = if full <= left { (cfg.period_s, full) } else { (left / p.throughput, left) };
        let e = p.avg_power_w * dt;
        let g = grams_co2(e, ci);
        periods.push(PeriodRecord {
            index: i,
            ci_forecast: forecast,
            ci_actual: ci,
            limit_w: p.limit_w,
            seconds: dt,
            samples,
            energy_j: e,
            grams_co2: g,
        });
        left -= samples;
        secs += dt;
        joules += e;
        grams += g;
    }
    if left > 1e-9 * cfg.total_samples {
        return Err(format!(
            "chase: the carbon-intensity trace ({} periods) ends before the work does ({left} samples left)",
            actual.len()
        ));
    }
    Ok(ChaseRun { periods, total_seconds: secs, total_energy_j: joules, total_grams_co2: grams })
}

/// Runs the Chase controller over an actual carbon-intensity trace (one value per period). At the start of each period
/// the forecaster predicts the intensity from the previous period's actual value (`prev0` for the first), Eq. 6 picks the
/// limit, and the period is charged at the actual intensity.
pub fn run_chase(
    profile: &PowerProfile,
    cfg: &ChaseConfig,
    forecaster: &Forecaster,
    t0: usize,
    prev0: f64,
    actual: &[f64],
) -> Res<ChaseRun> {
    let mut prev = prev0;
    simulate(cfg, actual, |i, ci| {
        let f = forecaster.predict(t0 + i, prev);
        prev = ci;
        Ok((f, *choose_power_limit(profile, cfg.eta, f, cfg.max_power_w, cfg.max_ci)?))
    })
}

/// "Normal training": the default (maximum) power limit throughout.
pub fn run_normal(profile: &PowerProfile, cfg: &ChaseConfig, actual: &[f64]) -> Res<ChaseRun> {
    let p = *profile.max_point();
    simulate(cfg, actual, |_, ci| Ok((ci, p)))
}

/// The paper's two headline metrics for `chase` against `normal`: fractional carbon reduction and fractional training-time
/// increase (13.6% and 2.5% in Section 4.2).
pub fn compare(chase: &ChaseRun, normal: &ChaseRun) -> (f64, f64) {
    (
        (normal.total_grams_co2 - chase.total_grams_co2) / normal.total_grams_co2,
        (chase.total_seconds - normal.total_seconds) / normal.total_seconds,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxflow::testutil::Rng;

    fn pp(l: f64, t: f64, p: f64) -> PowerPoint {
        PowerPoint { limit_w: l, throughput: t, avg_power_w: p }
    }

    // Arithmetic on Eq. 6 with a synthetic two-point profile (the numbers are ours; the formula is the paper's):
    // eta 0.5, MaxPower 300 W, MaxCI 750 g/kWh (Section 4.2's constants).
    //   A (300 W limit, 100 samples/s, 290 W):  CI 400 -> (0.5*290*400 + 0.5*300*750)/100 = 1705,
    //                                           CI 750 -> (0.5*290*750 + 112500)/100 = 2212.5
    //   B (200 W limit,  80 samples/s, 170 W):  CI 400 -> (0.5*170*400 + 112500)/80 = 1831.25,
    //                                           CI 750 -> (0.5*170*750 + 112500)/80 = 2203.125
    #[test]
    fn equation_6_by_hand_and_the_crossover() {
        let (a, b) = (pp(300.0, 100.0, 290.0), pp(200.0, 80.0, 170.0));
        let (mp, mc) = (paper::A40_MAX_POWER_W, paper::MAX_CARBON_INTENSITY_G_PER_KWH);
        assert!((period_cost(&a, 0.5, 400.0, mp, mc) - 1705.0).abs() < 1e-9);
        assert!((period_cost(&b, 0.5, 400.0, mp, mc) - 1831.25).abs() < 1e-9);
        assert!((period_cost(&a, 0.5, 750.0, mp, mc) - 2212.5).abs() < 1e-9);
        assert!((period_cost(&b, 0.5, 750.0, mp, mc) - 2203.125).abs() < 1e-9);
        let prof = PowerProfile::new(vec![b, a]).unwrap();
        assert_eq!(choose_power_limit(&prof, 0.5, 400.0, mp, mc).unwrap().limit_w, 300.0, "clean grid: run fast");
        assert_eq!(choose_power_limit(&prof, 0.5, 750.0, mp, mc).unwrap().limit_w, 200.0, "dirty grid: slow down");
    }

    fn random_profile(rng: &mut Rng) -> PowerProfile {
        // Throughput concave in the limit, power below the limit: like a real GPU.
        let n = 3 + rng.below(6) as usize;
        let pts: Vec<PowerPoint> = (0..n)
            .map(|k| {
                let limit = 100.0 + 25.0 * k as f64 * (1.0 + rng.unit() * 0.1) + k as f64 * 1e-3;
                let thr = 40.0 * (limit / 100.0).powf(0.35 + 0.2 * rng.unit());
                PowerPoint { limit_w: limit, throughput: thr, avg_power_w: limit * (0.8 + 0.2 * rng.unit()) }
            })
            .collect();
        PowerProfile::new(pts).unwrap()
    }

    #[test]
    fn eta_extremes_ignore_carbon_intensity() {
        let mut rng = Rng(0xE7037ED1A0B428DB);
        for _ in 0..200 {
            let prof = random_profile(&mut rng);
            let (mp, mc) = (300.0, 750.0);
            let fastest = prof.points.iter().max_by(|a, b| a.throughput.partial_cmp(&b.throughput).unwrap()).unwrap();
            let leanest = prof.points.iter().min_by(|a, b| a.energy_per_sample_j().partial_cmp(&b.energy_per_sample_j()).unwrap()).unwrap();
            for ci in [0.0, 100.0, 400.0, 750.0, 1000.0] {
                assert_eq!(choose_power_limit(&prof, 0.0, ci, mp, mc).unwrap(), fastest, "eta 0 is time only");
                if ci > 0.0 {
                    assert_eq!(choose_power_limit(&prof, 1.0, ci, mp, mc).unwrap(), leanest, "eta 1 is energy per sample");
                }
            }
        }
    }

    #[test]
    fn dirtier_grid_never_chooses_a_hungrier_limit() {
        // Eq. 6 is linear in CI with a positive coefficient on energy per sample, so the chosen energy per sample is
        // non-increasing in CI, whatever the profile and eta.
        let mut rng = Rng(0x8EBC6AF09C88C6E3);
        for _ in 0..300 {
            let prof = random_profile(&mut rng);
            let eta = rng.unit();
            let mut prev = f64::INFINITY;
            for k in 0..=20 {
                let ci = 50.0 * k as f64;
                let p = choose_power_limit(&prof, eta, ci, 300.0, 750.0).unwrap();
                assert!(p.energy_per_sample_j() <= prev + 1e-12, "eta {eta} ci {ci}");
                prev = p.energy_per_sample_j();
            }
        }
    }

    #[test]
    fn choice_is_the_brute_force_argmin() {
        let mut rng = Rng(0x1D8E4E27C47D124F);
        for _ in 0..200 {
            let prof = random_profile(&mut rng);
            let (eta, ci) = (rng.unit(), 800.0 * rng.unit());
            let got = choose_power_limit(&prof, eta, ci, 300.0, 750.0).unwrap();
            let min = prof.points.iter().map(|p| period_cost(p, eta, ci, 300.0, 750.0)).fold(f64::INFINITY, f64::min);
            assert_eq!(period_cost(got, eta, ci, 300.0, 750.0), min);
        }
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(PowerProfile::new(vec![]).is_err());
        assert!(PowerProfile::new(vec![pp(0.0, 1.0, 1.0)]).is_err());
        assert!(PowerProfile::new(vec![pp(100.0, 1.0, 1.0), pp(100.0, 2.0, 2.0)]).is_err());
        let prof = PowerProfile::new(vec![pp(100.0, 1.0, 90.0)]).unwrap();
        assert!(choose_power_limit(&prof, 1.5, 100.0, 300.0, 750.0).is_err());
        assert!(choose_power_limit(&prof, 0.5, -1.0, 300.0, 750.0).is_err());
        assert!(choose_power_limit(&prof, 0.5, 1.0, 0.0, 750.0).is_err());
        assert!(Forecaster::fit(&[1.0; 5], 48, 0).is_err());
        assert!(Forecaster::fit(&[1.0; 10], 1, 0).is_err());
        assert!(Forecaster::fit(&[1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0], 48, 0).is_err());
        assert!(mape(&[], &[]).is_err() && mape(&[0.0], &[1.0]).is_err() && mape(&[1.0], &[1.0, 2.0]).is_err());
    }

    /// A series that obeys Eq. 1 exactly: CI(t) = 8 sin + 3 cos + 0.6 CI(t-1) + 90. Least squares must recover it.
    fn exact_series(n: usize) -> Vec<f64> {
        let mut s = vec![450.0];
        for t in 1..n {
            let a = 2.0 * std::f64::consts::PI * (t % 48) as f64 / 48.0;
            s.push(8.0 * a.sin() + 3.0 * a.cos() + 0.6 * s[t - 1] + 90.0);
        }
        s
    }

    #[test]
    fn forecaster_recovers_an_exact_eq_1_process() {
        let s = exact_series(552);
        let m = Forecaster::fit(&s[..48], 48, 0).unwrap();
        for (got, want) in m.coef.iter().zip([8.0, 3.0, 0.6, 90.0]) {
            assert!((got - want).abs() < 1e-3, "{:?}", m.coef);
        }
        let held_out = &s[48..];
        let pred = one_step_forecasts(&m, &s, 0);
        let mape_v = mape(&s[1..], &pred).unwrap();
        assert!(mape_v < 1e-4, "MAPE {mape_v}");
        // Held-out slice only (the paper tests on the 504 points after the first day).
        let tail = mape(&held_out[1..], &pred[48..]).unwrap();
        assert!(tail < 1e-4);
    }

    #[test]
    fn forecaster_beats_persistence_on_a_diurnal_series() {
        // A deterministic diurnal series with a small deterministic wobble.
        let s: Vec<f64> = (0..552)
            .map(|t| {
                let a = 2.0 * std::f64::consts::PI * (t % 48) as f64 / 48.0;
                500.0 + 120.0 * a.sin() - 60.0 * a.cos() + 8.0 * ((t * 37 % 11) as f64 - 5.0) / 5.0
            })
            .collect();
        let m = Forecaster::fit(&s[..48], 48, 0).unwrap();
        let ours = mape(&s[49..], &one_step_forecasts(&m, &s, 0)[48..]).unwrap();
        let base = mape(&s[49..], &persistence_forecasts(&s)[48..]).unwrap();
        assert!(ours < base, "ours {ours} vs persistence {base}");
    }

    #[test]
    fn constant_history_does_not_break_the_fit() {
        let m = Forecaster::fit(&[300.0; 48], 48, 0).unwrap();
        assert!((m.predict(10, 300.0) - 300.0).abs() < 1e-3);
        assert!(m.predict(3, 0.0) >= 0.0);
    }

    fn diurnal_trace(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| {
                let a = 2.0 * std::f64::consts::PI * (t % 48) as f64 / 48.0;
                (450.0 + 250.0 * (a - 1.0).sin()).clamp(120.0, 750.0)
            })
            .collect()
    }

    fn a40_like() -> PowerProfile {
        PowerProfile::new(vec![
            pp(100.0, 52.0, 95.0),
            pp(150.0, 71.0, 140.0),
            pp(200.0, 84.0, 185.0),
            pp(250.0, 92.0, 232.0),
            pp(300.0, 96.0, 280.0),
        ])
        .unwrap()
    }

    #[test]
    fn chase_trades_a_little_time_for_less_carbon_on_a_synthetic_day() {
        let trace = diurnal_trace(48 * 5);
        let model = Forecaster::fit(&trace[..48], 48, 0).unwrap();
        let cfg = ChaseConfig { eta: 0.6, max_power_w: 300.0, max_ci: 750.0, period_s: 1800.0, total_samples: 96.0 * 1800.0 * 60.0 };
        let prof = a40_like();
        let chase = run_chase(&prof, &cfg, &model, 48, trace[47], &trace[48..]).unwrap();
        let normal = run_normal(&prof, &cfg, &trace[48..]).unwrap();
        let (carbon_cut, time_up) = compare(&chase, &normal);
        assert!(carbon_cut > 0.0, "carbon must fall: {carbon_cut}");
        assert!(time_up > 0.0 && time_up < 1.0, "time rises, but by less than 100%: {time_up}");
        // Work done is identical.
        let done: f64 = chase.periods.iter().map(|p| p.samples).sum();
        assert!((done - cfg.total_samples).abs() < 1e-6 * cfg.total_samples);
        // It slowed down when the grid was dirtier: the average limit in the dirtiest third is below the cleanest third.
        let mut by_ci: Vec<&PeriodRecord> = chase.periods.iter().collect();
        by_ci.sort_by(|a, b| a.ci_actual.partial_cmp(&b.ci_actual).unwrap());
        let k = by_ci.len() / 3;
        let clean: f64 = by_ci[..k].iter().map(|p| p.limit_w).sum::<f64>() / k as f64;
        let dirty: f64 = by_ci[by_ci.len() - k..].iter().map(|p| p.limit_w).sum::<f64>() / k as f64;
        assert!(dirty < clean, "dirty {dirty} !< clean {clean}");
    }

    #[test]
    fn eta_zero_reproduces_normal_training() {
        let trace = diurnal_trace(48 * 3);
        let model = Forecaster::fit(&trace[..48], 48, 0).unwrap();
        let cfg = ChaseConfig { eta: 0.0, max_power_w: 300.0, max_ci: 750.0, period_s: 1800.0, total_samples: 96.0 * 1800.0 * 30.0 };
        let chase = run_chase(&a40_like(), &cfg, &model, 48, trace[47], &trace[48..]).unwrap();
        let normal = run_normal(&a40_like(), &cfg, &trace[48..]).unwrap();
        assert!((chase.total_seconds - normal.total_seconds).abs() < 1e-9);
        assert!((chase.total_grams_co2 - normal.total_grams_co2).abs() < 1e-9);
    }

    #[test]
    fn short_trace_is_an_error_not_a_silent_truncation() {
        let cfg = ChaseConfig { eta: 0.5, max_power_w: 300.0, max_ci: 750.0, period_s: 1800.0, total_samples: 1e12 };
        assert!(run_normal(&a40_like(), &cfg, &[300.0; 5]).unwrap_err().contains("ends before"));
        let bad = ChaseConfig { period_s: 0.0, ..cfg };
        assert!(run_normal(&a40_like(), &bad, &[300.0; 5]).is_err());
    }

    #[test]
    fn grams_conversion() {
        // 1 kWh at 400 g/kWh is 400 g.
        assert!((grams_co2(3.6e6, 400.0) - 400.0).abs() < 1e-9);
    }

    #[test]
    fn paper_constants_are_the_published_ones() {
        // Chase Table 1 and Section 4.2; SVR is the best of the five.
        let best = paper::TABLE_1_MAPE_PERCENT.iter().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
        assert_eq!(best.0, "Support Vector Regression");
        assert_eq!(paper::STEPS_PER_DAY as u32 * paper::STEP_MINUTES, 24 * 60);
        assert_eq!((paper::A40_MAX_POWER_W, paper::MAX_CARBON_INTENSITY_G_PER_KWH), (300.0, 750.0));
    }
}
