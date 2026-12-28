//! Trapezoid integration of power samples, and the polling-period rule for power-only sources.
//!
//! Zeus integrates a power log with `sklearn.metrics.auc` (trapezoid rule) in `zeus/utils/metric.py::energy` and
//! `zeus/monitor/power.py`; this is the same rule with the boundary handling made explicit.
//!
//! Accuracy caveats, all inherent to sampling a power sensor (docs/research/zeus.md 2.2):
//! - NVIDIA power fields refresh at most about 10 Hz, so a pulse shorter than the refresh period can be missed entirely
//!   or counted for a whole period. Polling faster than the refresh period gains nothing.
//! - The integral covers only the span between the first and last sample inside the window. [`EdgePolicy::Strict`]
//!   reports the uncovered head and tail instead of inventing power there; [`EdgePolicy::Hold`] extends the first and
//!   last reading to the window edges and says so.
//! - A power sensor is board power, not wall-socket power.

use crate::error::{MResult, MeterError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerSample {
    pub t_ns: u64,
    pub mw: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgePolicy {
    /// Integrate only between the first and last sample inside `[start, end]` (interpolating at the edges when samples
    /// straddle them). Uncovered time is reported.
    Strict,
    /// Hold the first reading back to `start` and the last reading forward to `end`.
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Integral {
    pub joules: f64,
    /// Seconds bracketed by source samples, excluding held edge estimates.
    pub covered_s: f64,
    pub window_s: f64,
    /// Longest original source-sample interval intersecting the window; not clipped or held-edge duration.
    pub max_gap_s: f64,
    /// Integration points including interpolated/held endpoints; identical duplicate timestamps collapse.
    pub samples_used: usize,
    /// True when `Hold` filled any edge.
    pub edges_held: bool,
}

impl Integral {
    /// Fraction bracketed by actual source samples, excluding held estimates, in `[0, 1]`.
    /// This is temporal coverage, not a claim that interpolation is accurate; inspect `max_gap_s`.
    pub fn coverage(&self) -> f64 {
        if self.window_s <= 0.0 {
            0.0
        } else {
            (self.covered_s / self.window_s).min(1.0)
        }
    }
}

fn lerp(a: PowerSample, b: PowerSample, t_ns: u64) -> f64 {
    if b.t_ns == a.t_ns {
        return a.mw as f64;
    }
    let f = (t_ns - a.t_ns) as f64 / (b.t_ns - a.t_ns) as f64;
    a.mw as f64 + f * (b.mw as f64 - a.mw as f64)
}

/// Integrate `samples` (non-decreasing `t_ns`) over `[start_ns, end_ns]`. Joules = sum of trapezoids of mW over seconds / 1000.
pub fn trapezoid(samples: &[PowerSample], start_ns: u64, end_ns: u64, edges: EdgePolicy) -> MResult<Integral> {
    if end_ns <= start_ns {
        return Err(MeterError::Insufficient("window has no duration".into()));
    }
    let mut max_gap_s = 0.0_f64;
    for w in samples.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b.t_ns < a.t_ns {
            return Err(MeterError::Insufficient("power samples are not in time order".into()));
        }
        if a.t_ns == b.t_ns && a.mw != b.mw {
            return Err(MeterError::Insufficient("conflicting power samples at one timestamp".into()));
        }
        if b.t_ns > start_ns && a.t_ns < end_ns {
            max_gap_s = max_gap_s.max((b.t_ns - a.t_ns) as f64 / 1e9);
        }
    }
    // Build the clipped series: (t_ns, mW as f64) points inside [start, end], plus interpolated edge points.
    let mut pts: Vec<(u64, f64)> = Vec::new();
    for (i, s) in samples.iter().enumerate() {
        if s.t_ns < start_ns || s.t_ns > end_ns {
            continue;
        }
        if pts.is_empty() && s.t_ns > start_ns && i > 0 {
            pts.push((start_ns, lerp(samples[i - 1], *s, start_ns)));
        }
        pts.push((s.t_ns, s.mw as f64));
    }
    if let Some(&(last_t, _)) = pts.last() {
        if last_t < end_ns {
            if let Some(next) = samples.iter().find(|s| s.t_ns > end_ns) {
                let prev = samples.iter().rfind(|s| s.t_ns <= end_ns && s.t_ns >= last_t).copied().unwrap_or(*next);
                pts.push((end_ns, lerp(prev, *next, end_ns)));
            }
        }
    } else if let (Some(a), Some(b)) = (samples.iter().rfind(|s| s.t_ns < start_ns), samples.iter().find(|s| s.t_ns > end_ns)) {
        // Window strictly between two samples.
        pts.push((start_ns, lerp(*a, *b, start_ns)));
        pts.push((end_ns, lerp(*a, *b, end_ns)));
    }
    pts.dedup_by_key(|p| p.0);
    if pts.len() < 2 && !(edges == EdgePolicy::Hold && !pts.is_empty()) {
        return Err(MeterError::Insufficient(format!("{} usable power sample(s) in the window; need at least 2", pts.len())));
    }
    // Preserve the bracketed time before extending estimates over unobserved edges.
    let covered = (pts.last().unwrap().0 - pts[0].0) as f64 / 1e9;
    let mut edges_held = false;
    if edges == EdgePolicy::Hold {
        let (t0, p0) = pts[0];
        if t0 > start_ns {
            pts.insert(0, (start_ns, p0));
            edges_held = true;
        }
        let (t1, p1) = *pts.last().unwrap();
        if t1 < end_ns {
            pts.push((end_ns, p1));
            edges_held = true;
        }
    }
    let mut mj_s = 0.0; // milliwatt-seconds = millijoules
    for w in pts.windows(2) {
        let dt = (w[1].0 - w[0].0) as f64 / 1e9;
        mj_s += 0.5 * (w[0].1 + w[1].1) * dt;
    }
    Ok(Integral {
        joules: mj_s / 1000.0,
        covered_s: covered,
        window_s: (end_ns - start_ns) as f64 / 1e9,
        max_gap_s,
        samples_used: pts.len(),
        edges_held,
    })
}

/// Rule of `zeus/monitor/power.py::infer_gpu_counter_update_period`: from a burst of back-to-back samples, drop the
/// first 10, find the times the reading changed, take the smallest gap between changes; no usable gap gives 0.1 s.
/// Returns the sensor refresh period in seconds (not yet halved).
pub fn infer_update_period_s(burst: &[PowerSample]) -> f64 {
    let rest = burst.get(10..).unwrap_or(&[]);
    let mut changed: Vec<u64> = Vec::new();
    if let Some(first) = rest.first() {
        let mut prev = first.mw;
        for s in rest {
            if s.mw != prev {
                changed.push(s.t_ns);
                prev = s.mw;
            }
        }
    }
    changed.windows(2).map(|w| (w[1] - w[0]) as f64 / 1e9).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |y| y.min(x)))).unwrap_or(0.1)
}

/// Zeus polls at half the sensor refresh period, so each refresh is seen at least once, and never slower than 0.1 s.
pub fn poll_period_s(update_period_s: f64) -> f64 {
    (update_period_s / 2.0).min(0.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(t_s: f64, w: f64) -> PowerSample {
        PowerSample { t_ns: (t_s * 1e9).round() as u64, mw: (w * 1000.0).round() as u32 }
    }

    fn ns(t_s: f64) -> u64 {
        (t_s * 1e9).round() as u64
    }

    #[test]
    fn constant_power_is_power_times_time() {
        let v: Vec<_> = (0..=10).map(|i| s(i as f64, 250.0)).collect();
        let r = trapezoid(&v, 0, ns(10.0), EdgePolicy::Strict).unwrap();
        assert!((r.joules - 2500.0).abs() < 1e-9);
        assert_eq!((r.coverage(), r.samples_used, r.edges_held), (1.0, 11, false));
    }

    #[test]
    fn linear_ramp_is_exact_for_the_trapezoid_rule() {
        // 0 W to 100 W over 10 s: area = 500 J.
        let v: Vec<_> = (0..=10).map(|i| s(i as f64, 10.0 * i as f64)).collect();
        assert!((trapezoid(&v, 0, ns(10.0), EdgePolicy::Strict).unwrap().joules - 500.0).abs() < 1e-9);
    }

    #[test]
    fn edges_are_interpolated_when_samples_straddle_the_window() {
        // Ramp 0..100 W over 10 s; window [2, 8]: area = (20+80)/2*6 = 300 J.
        let v: Vec<_> = (0..=10).map(|i| s(i as f64, 10.0 * i as f64)).collect();
        let r = trapezoid(&v, ns(2.5), ns(7.5), EdgePolicy::Strict).unwrap();
        assert!((r.joules - 250.0).abs() < 1e-9, "{}", r.joules);
        let w = trapezoid(&v, ns(2.0), ns(8.0), EdgePolicy::Strict).unwrap();
        assert!((w.joules - 300.0).abs() < 1e-9);
    }

    #[test]
    fn strict_reports_uncovered_edges_and_hold_fills_them() {
        let v = vec![s(1.0, 100.0), s(2.0, 100.0), s(3.0, 100.0)];
        let strict = trapezoid(&v, 0, ns(4.0), EdgePolicy::Strict).unwrap();
        assert!((strict.joules - 200.0).abs() < 1e-9);
        assert!((strict.coverage() - 0.5).abs() < 1e-12);
        let hold = trapezoid(&v, 0, ns(4.0), EdgePolicy::Hold).unwrap();
        assert!((hold.joules - 400.0).abs() < 1e-9);
        assert!(hold.edges_held && (hold.coverage() - 0.5).abs() < 1e-12);
        assert_eq!((hold.covered_s, hold.window_s, hold.max_gap_s), (2.0, 4.0, 1.0));
    }

    #[test]
    fn single_or_duplicate_sample_is_not_measured_temporal_coverage() {
        let sample = s(1.0, 100.0);
        assert!(trapezoid(&[sample, sample], 0, ns(2.0), EdgePolicy::Strict).is_err());
        let hold = trapezoid(&[sample, sample], 0, ns(2.0), EdgePolicy::Hold).unwrap();
        assert_eq!((hold.joules, hold.coverage(), hold.max_gap_s), (200.0, 0.0, 0.0));
        assert!(hold.edges_held);
    }

    #[test]
    fn conflicting_timestamp_is_refused_and_equal_duplicate_is_invariant() {
        let a = s(0.0, 100.0);
        let b = s(0.0, 200.0);
        let c = s(2.0, 300.0);
        for v in [[a, b, c], [b, a, c]] {
            assert!(trapezoid(&v, 0, ns(2.0), EdgePolicy::Strict).is_err());
            assert!(trapezoid(&v, 0, ns(2.0), EdgePolicy::Hold).is_err());
        }
        assert_eq!(
            trapezoid(&[a, a, c], 0, ns(2.0), EdgePolicy::Strict).unwrap(),
            trapezoid(&[a, c], 0, ns(2.0), EdgePolicy::Strict).unwrap()
        );
    }

    #[test]
    fn too_few_samples_is_an_error_like_sklearn_auc() {
        assert!(trapezoid(&[s(1.0, 100.0)], 0, ns(2.0), EdgePolicy::Strict).is_err());
        assert!(trapezoid(&[], 0, ns(2.0), EdgePolicy::Strict).is_err());
        assert!(trapezoid(&[s(1.0, 1.0), s(0.5, 1.0)], 0, ns(2.0), EdgePolicy::Strict).is_err());
        assert!(trapezoid(&[s(1.0, 1.0), s(2.0, 1.0)], ns(2.0), ns(2.0), EdgePolicy::Strict).is_err());
    }

    #[test]
    fn window_strictly_between_two_samples() {
        let v = vec![s(0.0, 100.0), s(10.0, 200.0)];
        let r = trapezoid(&v, ns(4.0), ns(6.0), EdgePolicy::Strict).unwrap();
        assert!((r.joules - 300.0).abs() < 1e-9); // 140 W .. 160 W over 2 s
        assert_eq!((r.covered_s, r.max_gap_s, r.coverage()), (2.0, 10.0, 1.0));
    }

    #[test]
    fn caveat_short_pulse_between_samples_is_invisible() {
        // 300 W for 100 ms inside an otherwise 100 W second, sampled once per second: truth 120 J, trapezoid 100 J.
        let v = vec![s(0.0, 100.0), s(1.0, 100.0)];
        let est = trapezoid(&v, 0, ns(1.0), EdgePolicy::Strict).unwrap().joules;
        let truth: f64 = 100.0 * 0.9 + 300.0 * 0.1;
        assert!((est - 100.0).abs() < 1e-9 && (truth - 120.0).abs() < 1e-9);
    }

    #[test]
    fn caveat_sample_during_pulse_overcounts_a_whole_period() {
        // Same pulse, but the sample at t=1 lands on it: trapezoid counts 200 W average over the second.
        let v = vec![s(0.0, 100.0), s(1.0, 300.0)];
        assert!((trapezoid(&v, 0, ns(1.0), EdgePolicy::Strict).unwrap().joules - 200.0).abs() < 1e-9);
    }

    #[test]
    fn update_period_is_min_gap_between_changes_after_dropping_ten() {
        // Reading changes every 100 ms, except one 50 ms step: the minimum gap wins.
        let mut v: Vec<PowerSample> = (0..10).map(|i| PowerSample { t_ns: i * 1_000_000, mw: 1 }).collect();
        for (mw, t) in (2u32..).zip([0u64, 100, 200, 250, 350]) {
            v.push(PowerSample { t_ns: 100_000_000 + t * 1_000_000, mw });
        }
        assert!((infer_update_period_s(&v) - 0.05).abs() < 1e-9);
        assert_eq!(infer_update_period_s(&v[..10]), 0.1);
        assert_eq!(infer_update_period_s(&[]), 0.1);
    }

    #[test]
    fn poll_period_is_half_the_refresh_and_capped_at_a_tenth() {
        assert!((poll_period_s(0.05) - 0.025).abs() < 1e-12);
        assert_eq!(poll_period_s(1.0), 0.1);
    }
}
