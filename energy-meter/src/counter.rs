//! Wrap-safe cumulative energy from a raw counter.
//!
//! Rust port, modified, of the wraparound compensation in zeusd `devices/cpu/rapl.rs` (`RaplCpu::get_cpu_energy`,
//! Apache-2.0, ml-energy/zeus): when a read is smaller than the previous read the counter wrapped once, and the
//! cumulative value is `raw + wraps * max_energy_range`.
//!
//! Changes from zeusd: (1) the same tracker serves any counter, with `max_raw: None` meaning "never wraps", where a
//! decrease is a driver reload or counter reset (NVML's counter is since driver load) and is reported as a new
//! `generation` instead of being silently subtracted (zeus `energy.py::end_window` has no such guard, docs/research
//! /zeus.md 6.2); (2) a read taken later than one wrap period at the device's power ceiling is flagged
//! `possible_missed_wrap`, because a wrap that happened twice between reads is indistinguishable from one (zeusd's 30 s
//! keepalive is the mitigation; [`keepalive_interval_s`] computes the interval for a given counter).

use crate::device::CounterSpec;

#[derive(Clone, Debug)]
pub struct CounterTracker {
    spec: CounterSpec,
    last_raw: Option<u64>,
    last_mono_ns: Option<u64>,
    wraps: u64,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterReading {
    pub raw: u64,
    /// Cumulative since the first observation of this generation, plus the counter's own starting offset, in microjoules.
    pub cumulative_uj: u128,
    pub wraps: u64,
    /// Incremented on every reset. A window whose start and end generations differ is not a measurement.
    pub generation: u64,
    pub possible_missed_wrap: bool,
}

impl CounterTracker {
    pub fn new(spec: CounterSpec) -> CounterTracker {
        CounterTracker { spec, last_raw: None, last_mono_ns: None, wraps: 0, generation: 0 }
    }

    pub fn spec(&self) -> CounterSpec {
        self.spec
    }

    /// Feed one raw read taken at monotonic time `mono_ns`. `max_power_w` enables the missed-wrap check.
    pub fn observe(&mut self, raw: u64, mono_ns: u64, max_power_w: Option<f64>) -> CounterReading {
        let mut missed = false;
        if let Some(last) = self.last_raw {
            if raw < last {
                match self.spec.max_raw {
                    Some(_) => self.wraps += 1,
                    None => {
                        self.generation += 1;
                        self.wraps = 0;
                    }
                }
            }
            if let (Some(p), Some(t0), Some(_)) = (max_power_w, self.last_mono_ns, self.spec.max_raw) {
                if let Some(period) = wrap_period_s(self.spec, p) {
                    missed = mono_ns.saturating_sub(t0) as f64 / 1e9 > period;
                }
            }
        }
        self.last_raw = Some(raw);
        self.last_mono_ns = Some(mono_ns);
        let modulus = self.spec.max_raw.unwrap_or(0) as u128;
        let ticks = raw as u128 + self.wraps as u128 * modulus;
        CounterReading {
            raw,
            cumulative_uj: ticks * self.spec.unit_uj as u128,
            wraps: self.wraps,
            generation: self.generation,
            possible_missed_wrap: missed,
        }
    }
}

/// Seconds for a wrapping counter to wrap at constant draw `power_w`. `None` for a non-wrapping or degenerate counter.
pub fn wrap_period_s(spec: CounterSpec, power_w: f64) -> Option<f64> {
    let max = spec.max_raw?;
    if max == 0 || !(power_w.is_finite() && power_w > 0.0) {
        return None;
    }
    Some(max as f64 * spec.unit_uj as f64 / 1e6 / power_w)
}

/// How often to read a wrapping counter so no wrap goes unseen: a quarter of the wrap period at the power ceiling
/// (docs/research/zeus.md section 7, "keepalive reader at <= wrap/4"). zeusd uses a fixed 30 s.
pub fn keepalive_interval_s(spec: CounterSpec, max_power_w: f64) -> Option<f64> {
    wrap_period_s(spec, max_power_w).map(|p| p / 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rapl(max: u64) -> CounterTracker {
        CounterTracker::new(CounterSpec { unit_uj: 1, max_raw: Some(max) })
    }

    fn cum(t: &mut CounterTracker, raw: u64) -> u128 {
        t.observe(raw, 0, None).cumulative_uj
    }

    // The next five tests are the zeusd rapl.rs tests (monotonic_increase_no_wraparound, single_wraparound,
    // multiple_wraparounds, wraparound_to_zero, first_call_establishes_baseline) with the same numbers.
    #[test]
    fn zeusd_monotonic_increase_no_wraparound() {
        let mut t = rapl(1_000_000);
        for v in [100, 500, 1_000, 50_000, 999_999] {
            assert_eq!(cum(&mut t, v), v as u128);
        }
    }

    #[test]
    fn zeusd_single_wraparound() {
        let mut t = rapl(1_000_000);
        assert_eq!(cum(&mut t, 900_000), 900_000);
        assert_eq!(cum(&mut t, 100), 100 + 1_000_000);
        assert_eq!(cum(&mut t, 5_000), 5_000 + 1_000_000);
    }

    #[test]
    fn zeusd_multiple_wraparounds() {
        let mut t = rapl(1_000);
        assert_eq!(cum(&mut t, 800), 800);
        assert_eq!(cum(&mut t, 200), 200 + 1_000);
        assert_eq!(cum(&mut t, 900), 900 + 1_000);
        assert_eq!(cum(&mut t, 50), 50 + 2_000);
        assert_eq!(cum(&mut t, 30), 30 + 3_000);
    }

    #[test]
    fn zeusd_wraparound_to_zero() {
        let mut t = rapl(1_000_000);
        assert_eq!(cum(&mut t, 500_000), 500_000);
        assert_eq!(cum(&mut t, 0), 1_000_000);
    }

    #[test]
    fn zeusd_first_call_establishes_baseline() {
        let mut t = rapl(1_000_000);
        assert_eq!(cum(&mut t, 42_000), 42_000);
        assert_eq!(cum(&mut t, 100_000), 100_000);
    }

    #[test]
    fn zeusd_compensated_values_are_monotonic_under_rapid_wraparounds() {
        let mut t = rapl(100);
        let mut last = 0;
        for raw in [80, 30, 90, 10, 70, 20, 60, 5, 95, 0] {
            let c = cum(&mut t, raw);
            assert!(c >= last, "decreased {last} -> {c} at raw {raw}");
            last = c;
        }
    }

    #[test]
    fn unit_scales_ticks_to_microjoules() {
        let mut t = CounterTracker::new(CounterSpec { unit_uj: 1000, max_raw: None });
        assert_eq!(t.observe(7, 0, None).cumulative_uj, 7_000);
    }

    #[test]
    fn non_wrapping_decrease_is_a_reset_not_a_wrap() {
        let mut t = CounterTracker::new(CounterSpec { unit_uj: 1000, max_raw: None });
        let a = t.observe(5_000, 0, None);
        let b = t.observe(100, 1, None);
        assert_eq!((a.generation, b.generation, b.wraps), (0, 1, 0));
        assert_eq!(b.cumulative_uj, 100_000);
    }

    #[test]
    fn independent_trackers_wrap_independently() {
        let (mut cpu, mut dram) = (rapl(1_000), rapl(1_000));
        cum(&mut cpu, 800);
        cum(&mut dram, 600);
        assert_eq!(cum(&mut cpu, 100), 1_100);
        assert_eq!(cum(&mut dram, 900), 900);
    }

    #[test]
    fn wrap_period_and_keepalive() {
        // 2^32-style 262 143 328 850 uJ range (a common Intel package value) at 300 W is about 874 s.
        let spec = CounterSpec { unit_uj: 1, max_raw: Some(262_143_328_850) };
        let p = wrap_period_s(spec, 300.0).unwrap();
        assert!((p - 873.81).abs() < 0.01);
        assert!((keepalive_interval_s(spec, 300.0).unwrap() - p / 4.0).abs() < 1e-9);
        assert_eq!(wrap_period_s(CounterSpec { unit_uj: 1, max_raw: None }, 300.0), None);
        assert_eq!(wrap_period_s(spec, 0.0), None);
    }

    #[test]
    fn late_read_is_flagged_as_possible_missed_wrap() {
        let mut t = rapl(1_000_000); // 1 J range; at 100 W the period is 10 ms
        assert!(!t.observe(10, 0, Some(100.0)).possible_missed_wrap);
        assert!(!t.observe(20, 5_000_000, Some(100.0)).possible_missed_wrap);
        assert!(t.observe(30, 5_000_000 + 11_000_000, Some(100.0)).possible_missed_wrap);
    }
}
