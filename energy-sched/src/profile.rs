//! Per-computation time/energy profiles: the measured options, their Pareto filter, time quantisation, the frequency
//! lookup for a planned time, and the continuous cost model the min-cut needs.
//!
//! Rust port, modified, of `lowtime/lowtime/operation.py` (`ExecutionOption`, `CandidateExecutionOptions`,
//! `Operation.get_knob_for`) and `lowtime/lowtime/cost_model.py` (`ExponentialModel`) (ml-energy/lowtime, Apache-2.0,
//! commit adf48b6; see NOTICE). Perseus paper (arXiv:2312.06902): Section 4.1 (the relaxation: "fitting a continuous
//! exponential function a*e^(bt)+c to Pareto-optimal computation time and energy measurements for each forward and
//! backward computation"), Section 4.3 "Converting Back to GPU Frequencies" (the slowest frequency that executes no slower
//! than the planned time), Appendix D (why exponential), Eq. 4 (the cost of a computation is `e_i(f) - P_blocking * t_i(f)`).
//!
//! Differences. The Python fits the exponential with scipy's `curve_fit` from a grid of initial guesses; there is no scipy
//! here, so [`CostModel::fit`] solves for `a` and `c` exactly by linear least squares at each `b` and searches `b` over a
//! log grid followed by a golden-section refinement. It is deterministic and recovers exact exponentials (tested), but its
//! coefficients are not bit-identical to scipy's on noisy data (UNVERIFIED against the Python on real profiles; none was
//! available). Where the Python raises when the fit is not convex or fails, this falls back to a straight line through the
//! least-squares fit and says so in [`CostModel::kind`]. `quant_time` adds a `1e-9` relative guard to the floor so that
//! `0.003 / 0.001` quantises to 3, not 2.

use crate::Res;

/// One measured way to run a computation: a GPU frequency (the "knob"), the time it took and the energy it used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExecOption {
    pub freq_mhz: u32,
    pub time_s: f64,
    pub energy_j: f64,
}

impl ExecOption {
    pub fn new(freq_mhz: u32, time_s: f64, energy_j: f64) -> Res<ExecOption> {
        if !(time_s.is_finite() && time_s > 0.0 && energy_j.is_finite() && energy_j >= 0.0) {
            return Err(format!("option @{freq_mhz} MHz: time must be finite > 0 and energy finite >= 0, got {time_s} s, {energy_j} J"));
        }
        Ok(ExecOption { freq_mhz, time_s, energy_j })
    }
}

/// An option that survived filtering, with its quantised time and its cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub opt: ExecOption,
    /// `floor(time / unit_time)`.
    pub quant_time: i64,
    /// `energy - p_blocking * time` (Eq. 4).
    pub cost: f64,
}

/// A continuous cost as a function of quantised time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CostModel {
    /// `a * exp(b * (t - x0)) + c`, with `b < 0` and `a > 0`: convex and decreasing. Equal to lowtime's `a' * exp(b t) + c`
    /// with `a' = a * exp(-b * x0)`; `x0` only keeps the exponent small.
    Exponential { a: f64, b: f64, c: f64, x0: f64 },
    /// `slope * t + intercept` (two points, or an exponential fit that was not convex).
    Linear { slope: f64, intercept: f64 },
}

impl CostModel {
    pub fn eval(&self, t: f64) -> f64 {
        match *self {
            CostModel::Exponential { a, b, c, x0 } => a * (b * (t - x0)).exp() + c,
            CostModel::Linear { slope, intercept } => slope * t + intercept,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            CostModel::Exponential { .. } => "exponential",
            CostModel::Linear { .. } => "linear",
        }
    }

    /// Fits `(quant_time, cost)` points, which must have distinct times.
    pub fn fit(points: &[(f64, f64)]) -> Res<CostModel> {
        if points.is_empty() {
            return Err("cost model: no points".into());
        }
        let mut p = points.to_vec();
        p.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        if p.windows(2).any(|w| w[0].0 == w[1].0) || p.iter().any(|q| !q.0.is_finite() || !q.1.is_finite()) {
            return Err("cost model: points must be finite with distinct times".into());
        }
        if p.len() == 1 {
            return Ok(CostModel::Linear { slope: 0.0, intercept: p[0].1 });
        }
        let linear = linear_fit(&p);
        if p.len() == 2 {
            return Ok(linear);
        }
        let x0 = p[0].0;
        let span = p[p.len() - 1].0 - x0;
        // Candidate k in b = -k / span on a log grid, then golden-section around the best.
        let sse_at = |k: f64| -> Option<(f64, f64, f64)> { exp_ls(&p, x0, -k / span) };
        let mut best: Option<(f64, f64)> = None; // (sse, k)
        let grid = 240;
        let (k_lo, k_hi) = (1e-3f64, 80.0f64);
        for i in 0..=grid {
            let k = k_lo * (k_hi / k_lo).powf(i as f64 / grid as f64);
            if let Some((_, _, sse)) = sse_at(k) {
                if best.is_none_or(|(s, _)| sse < s) {
                    best = Some((sse, k));
                }
            }
        }
        let Some((_, k0)) = best else { return Ok(linear) };
        // The best fit sits at the flat edge of the grid: the data is not convex, a line is the honest model.
        if k0 <= k_lo * (k_hi / k_lo).powf(1.5 / grid as f64) {
            return Ok(linear);
        }
        let ratio = (k_hi / k_lo).powf(1.0 / grid as f64);
        let (mut lo, mut hi) = ((k0 / ratio).max(k_lo), (k0 * ratio).min(k_hi));
        let phi = 0.618_033_988_749_894_9_f64;
        for _ in 0..80 {
            let m1 = hi - phi * (hi - lo);
            let m2 = lo + phi * (hi - lo);
            let f1 = sse_at(m1).map_or(f64::INFINITY, |r| r.2);
            let f2 = sse_at(m2).map_or(f64::INFINITY, |r| r.2);
            if f1 < f2 {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let k = 0.5 * (lo + hi);
        match sse_at(k).or_else(|| sse_at(k0)) {
            Some((a, c, _)) => Ok(CostModel::Exponential { a, b: -k / span, c, x0 }),
            None => Ok(linear),
        }
    }
}

/// Least squares for `a * exp(b (x - x0)) + c` at fixed `b`. `None` unless `a > 0` (convex) and the system is regular.
fn exp_ls(p: &[(f64, f64)], x0: f64, b: f64) -> Option<(f64, f64, f64)> {
    let n = p.len() as f64;
    let (mut sg, mut sgg, mut sy, mut sgy) = (0.0, 0.0, 0.0, 0.0);
    for &(x, y) in p {
        let g = (b * (x - x0)).exp();
        sg += g;
        sgg += g * g;
        sy += y;
        sgy += g * y;
    }
    let det = n * sgg - sg * sg;
    if det.abs() < 1e-14 * (n * sgg).abs().max(1e-300) {
        return None;
    }
    let a = (n * sgy - sg * sy) / det;
    let c = (sgg * sy - sg * sgy) / det;
    if a <= 0.0 || !a.is_finite() || !c.is_finite() {
        return None;
    }
    let sse: f64 = p.iter().map(|&(x, y)| (a * (b * (x - x0)).exp() + c - y).powi(2)).sum();
    Some((a, c, sse))
}

fn linear_fit(p: &[(f64, f64)]) -> CostModel {
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let sxx: f64 = p.iter().map(|q| (q.0 - mx).powi(2)).sum();
    let sxy: f64 = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum();
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    CostModel::Linear { slope, intercept: my - slope * mx }
}

/// The candidate options of one computation type on one stage, and its cost model.
#[derive(Clone, Debug, PartialEq)]
pub struct OpProfile {
    pub name: String,
    pub unit_time_s: f64,
    pub p_blocking_w: f64,
    /// Sorted by `quant_time`, slowest first (lowtime's order).
    pub candidates: Vec<Candidate>,
    pub model: CostModel,
}

pub fn quantise(time_s: f64, unit_time_s: f64) -> i64 {
    let q = time_s / unit_time_s;
    (q + q.abs() * 1e-9).floor() as i64
}

impl OpProfile {
    /// Filters `raw` to the Pareto-optimal candidates, quantises, and fits the cost model.
    ///
    /// 1. Keep an option unless some other option has strictly lower time and strictly lower cost (after multiplying
    ///    this option's time and cost by `noise_factor`, 1.0 for none).
    /// 2. Among options sharing a `quant_time`, keep the one with the largest cost (rounding down makes it the closest).
    /// 3. Sort by `quant_time`, slowest first.
    pub fn build(name: &str, raw: &[ExecOption], unit_time_s: f64, p_blocking_w: f64, noise_factor: f64) -> Res<OpProfile> {
        if raw.is_empty() {
            return Err(format!("profile {name}: no options"));
        }
        if !(unit_time_s.is_finite()
            && unit_time_s > 0.0
            && p_blocking_w.is_finite()
            && p_blocking_w >= 0.0
            && noise_factor.is_finite()
            && noise_factor > 0.0)
        {
            return Err(format!("profile {name}: unit_time_s > 0, p_blocking_w >= 0, noise_factor > 0 required"));
        }
        let all: Vec<(ExecOption, f64)> = raw.iter().map(|o| (*o, o.energy_j - p_blocking_w * o.time_s)).collect();
        let mut sorted = all.clone();
        sorted.sort_by(|a, b| b.0.time_s.partial_cmp(&a.0.time_s).unwrap().then(b.0.freq_mhz.cmp(&a.0.freq_mhz)));
        let mut kept: Vec<(ExecOption, f64)> = Vec::new();
        for (o, cost) in &sorted {
            let (rt, rc) = (o.time_s * noise_factor, cost * noise_factor);
            if sorted.iter().any(|(other, oc)| other.time_s < rt && *oc < rc) {
                continue;
            }
            kept.push((*o, *cost));
        }
        kept.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(b.0.freq_mhz.cmp(&a.0.freq_mhz)));
        let mut seen = std::collections::BTreeSet::new();
        let mut candidates: Vec<Candidate> = Vec::new();
        for (o, cost) in kept {
            let q = quantise(o.time_s, unit_time_s);
            if seen.insert(q) {
                candidates.push(Candidate { opt: o, quant_time: q, cost });
            }
        }
        candidates.sort_by_key(|c| std::cmp::Reverse(c.quant_time));
        let pts: Vec<(f64, f64)> = candidates.iter().map(|c| (c.quant_time as f64, c.cost)).collect();
        let model = CostModel::fit(&pts).map_err(|e| format!("profile {name}: {e}"))?;
        Ok(OpProfile { name: name.to_string(), unit_time_s, p_blocking_w, candidates, model })
    }

    /// Longest quantised duration (the slowest, least energy option).
    pub fn max_duration(&self) -> i64 {
        self.candidates[0].quant_time
    }

    /// Shortest quantised duration (the fastest option).
    pub fn min_duration(&self) -> i64 {
        self.candidates[self.candidates.len() - 1].quant_time
    }

    /// Modelled cost at a quantised duration.
    pub fn cost_at(&self, duration: i64) -> f64 {
        self.model.eval(duration as f64)
    }

    /// The slowest candidate that still executes within `duration` (Perseus Section 4.3, "Converting Back to GPU
    /// Frequencies"). Below the fastest candidate, the fastest one.
    pub fn option_for(&self, duration: i64) -> &Candidate {
        // candidates are slowest first: the first one with quant_time <= duration.
        self.candidates.iter().find(|c| c.quant_time <= duration).unwrap_or(&self.candidates[self.candidates.len() - 1])
    }

    pub fn fastest(&self) -> &Candidate {
        &self.candidates[self.candidates.len() - 1]
    }

    pub fn slowest(&self) -> &Candidate {
        &self.candidates[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test vector from lowtime/tests/test_operation.py (ml-energy/lowtime @ adf48b6): four options at unit_time 1.0;
    // knob names one..four are encoded as freq_mhz 1000..4000. Energy is the test's `cost`, p_blocking is 0.
    fn lowtime_spec() -> OpProfile {
        let raw = [
            ExecOption::new(1000, 123.0, 3.0).unwrap(),
            ExecOption::new(3000, 789.0, 1.0).unwrap(),
            ExecOption::new(2000, 456.0, 2.0).unwrap(),
            ExecOption::new(4000, 234.0, 3.1).unwrap(),
        ];
        OpProfile::build("t", &raw, 1.0, 0.0, 1.0).unwrap()
    }

    #[test]
    fn lowtime_option_filtering_vector() {
        let s = lowtime_spec();
        assert_eq!(s.candidates.len(), 3);
        let knobs: Vec<u32> = s.candidates.iter().map(|c| c.opt.freq_mhz).collect();
        assert_eq!(knobs, vec![3000, 2000, 1000]);
        let q: Vec<i64> = s.candidates.iter().map(|c| c.quant_time).collect();
        assert_eq!(q, vec![789, 456, 123]);
        assert_eq!((s.min_duration(), s.max_duration()), (123, 789));
    }

    #[test]
    fn lowtime_knob_assignment_vector() {
        let s = lowtime_spec();
        for (d, knob) in [
            (20, 1000),
            (122, 1000),
            (123, 1000),
            (124, 1000),
            (234, 1000),
            (455, 1000),
            (456, 2000),
            (457, 2000),
            (458, 2000),
            (654, 2000),
            (788, 2000),
            (789, 3000),
            (790, 3000),
            (1234, 3000),
        ] {
            assert_eq!(s.option_for(d).opt.freq_mhz, knob, "duration {d}");
        }
    }

    #[test]
    fn cost_is_energy_minus_blocking_power_times_time() {
        // Eq. 4.
        let raw = [ExecOption::new(1410, 0.10, 40.0).unwrap(), ExecOption::new(900, 0.14, 33.0).unwrap()];
        let p = OpProfile::build("f", &raw, 0.001, 70.0, 1.0).unwrap();
        let c = p.candidates.iter().find(|c| c.opt.freq_mhz == 1410).unwrap();
        assert!((c.cost - (40.0 - 70.0 * 0.10)).abs() < 1e-12);
    }

    #[test]
    fn quantisation_does_not_lose_a_unit_to_float_error() {
        assert_eq!(quantise(0.003, 0.001), 3);
        assert_eq!(quantise(0.0029, 0.001), 2);
    }

    #[test]
    fn exponential_fit_recovers_an_exact_exponential() {
        // cost = 7 exp(-0.04 t) + 3 sampled at 6 integer times.
        let pts: Vec<(f64, f64)> =
            [100.0, 110.0, 125.0, 140.0, 160.0, 190.0].iter().map(|&t| (t, 7.0 * (-0.04f64 * (t - 100.0)).exp() + 3.0)).collect();
        let m = CostModel::fit(&pts).unwrap();
        assert_eq!(m.kind(), "exponential");
        for &(t, y) in &pts {
            assert!((m.eval(t) - y).abs() < 1e-6, "t={t}");
        }
        if let CostModel::Exponential { b, .. } = m {
            assert!((b + 0.04).abs() < 1e-5, "b = {b}");
        }
    }

    #[test]
    fn model_is_convex_and_decreasing() {
        let pts = [(10.0, 50.0), (12.0, 41.0), (15.0, 35.0), (20.0, 32.0)];
        let m = CostModel::fit(&pts).unwrap();
        let (y0, y1, y2) = (m.eval(11.0), m.eval(13.0), m.eval(17.0));
        assert!(y0 > y1 && y1 > y2);
        // convex: the midpoint lies below the chord
        assert!(m.eval(15.0) <= 0.5 * (m.eval(10.0) + m.eval(20.0)));
    }

    #[test]
    fn two_points_give_a_line_and_one_point_a_constant() {
        let m = CostModel::fit(&[(1.0, 10.0), (3.0, 4.0)]).unwrap();
        assert_eq!(m.kind(), "linear");
        assert!((m.eval(2.0) - 7.0).abs() < 1e-12);
        let c = CostModel::fit(&[(5.0, 9.0)]).unwrap();
        assert_eq!(c.eval(100.0), 9.0);
    }

    #[test]
    fn concave_data_falls_back_to_a_line() {
        // cost drops slowly then fast: no convex exponential fits.
        let m = CostModel::fit(&[(1.0, 10.0), (2.0, 9.0), (3.0, 6.0), (4.0, 1.0)]).unwrap();
        assert_eq!(m.kind(), "linear");
    }

    #[test]
    fn rejects_bad_input() {
        assert!(ExecOption::new(1, 0.0, 1.0).is_err());
        assert!(ExecOption::new(1, 1.0, f64::NAN).is_err());
        assert!(OpProfile::build("x", &[], 1.0, 0.0, 1.0).is_err());
        let o = [ExecOption::new(1, 1.0, 1.0).unwrap()];
        assert!(OpProfile::build("x", &o, 0.0, 0.0, 1.0).is_err());
        assert!(CostModel::fit(&[(1.0, 1.0), (1.0, 2.0)]).is_err());
        assert!(CostModel::fit(&[]).is_err());
    }

    #[test]
    fn a_single_option_cannot_vary() {
        let o = [ExecOption::new(1200, 0.05, 20.0).unwrap()];
        let p = OpProfile::build("x", &o, 0.001, 0.0, 1.0).unwrap();
        assert_eq!(p.min_duration(), p.max_duration());
    }
}
