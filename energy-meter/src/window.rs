//! Measurement windows: `begin_window(key)` / `end_window(key)` over a set of devices, counter or power sampling.
//!
//! Shape taken from zeus `monitor/energy.py::ZeusMonitor` (Apache-2.0): many concurrent named windows, a window starts
//! from the counter value at begin and its energy is `E(end) - E(start)`; `cancel_window` is `end_window(cancel=True)`;
//! `approx_instant_energy` substitutes `instant_power x elapsed` for a zero-energy window. Changes (Rust port,
//! modified): the counters are shared across windows so wrap tracking is continuous; a counter that went backwards
//! (driver reload) invalidates the device for the window instead of producing a negative or garbage number
//! (docs/research/zeus.md 6.2); devices that fail to read are flagged and excluded, never counted as zero; devices
//! without a trustworthy counter fall back to trapezoid integration of polled power ([`Meter::poll_power`]).
//!
//! Method choice per device: counter if the device has one and it is trusted (NVML on Volta+, RAPL, AMD after the
//! self-test), else power integration, else unavailable. Accuracy caveats of each method are in [`crate::integrate`]
//! and in the flags this module raises:
//! `short_window`, `zero_energy`, `below_counter_resolution`, `approx_instant_energy`, `counter_reset`,
//! `fell_back_to_power_integral`, `possible_missed_wrap`, `power_samples_sparse`, `edges_held`, `shared_device`,
//! `module_scope_includes_cpu`, `read_failed:<why>`, `unavailable`.

use crate::clock::Clock;
use crate::counter::{CounterReading, CounterTracker};
use crate::device::{DeviceKind, Method, PowerDevice, Scope, Sharing};
use crate::error::{MResult, MeterError};
use crate::integrate::{trapezoid, EdgePolicy, PowerSample};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct MeterOptions {
    /// Windows shorter than this are flagged `short_window`. Default 0.3 s: our own modelfold GEMV example needs a
    /// pass of at least 300 ms because the mJ counter ticks every 10 to 100 ms [R, ours: modelfold/examples/simt_gemv.rs].
    pub min_window_s: f64,
    /// Zeus `approx_instant_energy`: a counter window that reads zero is replaced by `power x elapsed`, and flagged.
    pub approx_instant_energy: bool,
    pub edge_policy: EdgePolicy,
    /// Power-integral windows covering less than this fraction are flagged `power_samples_sparse`.
    pub min_power_coverage: f64,
}

impl Default for MeterOptions {
    fn default() -> Self {
        MeterOptions { min_window_s: 0.3, approx_instant_energy: false, edge_policy: EdgePolicy::Strict, min_power_coverage: 0.9 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Counter,
    Power,
    Unavailable,
}

struct Slot {
    dev: Box<dyn PowerDevice>,
    tracker: Option<CounterTracker>,
    missed_wraps: u64,
}

impl Slot {
    fn mode(&self) -> Mode {
        let i = self.dev.info();
        if i.counter.is_some() && i.counter_trusted {
            Mode::Counter
        } else if i.power_method.is_some() {
            Mode::Power
        } else {
            Mode::Unavailable
        }
    }
}

struct Window {
    start_mono: u64,
    start_unix: u64,
    start: Vec<Result<Option<CounterReading>, String>>,
    start_missed: Vec<u64>,
    samples: Vec<Vec<PowerSample>>,
}

/// One device's result for one window.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceEnergy {
    pub id: String,
    pub name: String,
    pub kind: DeviceKind,
    pub scope: Scope,
    pub sharing: Sharing,
    /// How `joules` was obtained; `None` when nothing was measured.
    pub method: Option<Method>,
    /// `None` = not measured (unknown stays unknown, never 0).
    pub joules: Option<f64>,
    pub raw_start: Option<u64>,
    pub raw_end: Option<u64>,
    pub wraps: u64,
    pub counter_reset: bool,
    pub counter_trusted: bool,
    pub update_period_ms: Option<u32>,
    /// For power integrals: fraction bracketed by source samples, excluding held edges.
    /// Sampling/interpolation accuracy still depends on source cadence.
    pub power_coverage: Option<f64>,
    pub flags: Vec<String>,
}

impl DeviceEnergy {
    pub fn valid(&self) -> bool {
        self.joules.is_some()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub start_unix_ns: u64,
    pub end_unix_ns: u64,
    /// From the monotonic clock.
    pub wall_s: f64,
    pub devices: Vec<DeviceEnergy>,
}

impl Measurement {
    /// Historical raw sensor sum; overlapping scopes may double count.
    /// Use `Measurement::qualify_total` with a reviewed roster for a disjoint total.
    pub fn total_joules(&self) -> f64 {
        self.devices.iter().filter_map(|d| d.joules).sum()
    }
}

/// A cumulative counter read, for callers that track energy since an arbitrary start (the lease layer).
#[derive(Clone, Debug, PartialEq)]
pub struct CumulativeRead {
    pub id: String,
    pub cumulative_uj: Option<u128>,
    pub generation: u64,
    pub error: Option<String>,
}

pub struct Meter {
    slots: Vec<Slot>,
    clock: Arc<dyn Clock>,
    opts: MeterOptions,
    windows: BTreeMap<String, Window>,
}

impl Meter {
    pub fn new(devices: Vec<Box<dyn PowerDevice>>, clock: Arc<dyn Clock>, opts: MeterOptions) -> Meter {
        let slots = devices
            .into_iter()
            .map(|dev| {
                let tracker = dev.info().counter.map(CounterTracker::new);
                Slot { dev, tracker, missed_wraps: 0 }
            })
            .collect();
        Meter { slots, clock, opts, windows: BTreeMap::new() }
    }

    pub fn device_ids(&self) -> Vec<String> {
        self.slots.iter().map(|s| s.dev.info().id.clone()).collect()
    }

    pub fn infos(&self) -> Vec<crate::device::DeviceInfo> {
        self.slots.iter().map(|s| s.dev.info().clone()).collect()
    }

    pub fn open_windows(&self) -> Vec<String> {
        self.windows.keys().cloned().collect()
    }

    fn observe(slot: &mut Slot, now: u64) -> Result<CounterReading, String> {
        let raw = slot.dev.read_energy_raw().map_err(|e| e.to_string())?;
        let max_p = slot.dev.info().max_power_w;
        let r = slot.tracker.as_mut().ok_or("no counter")?.observe(raw, now, max_p);
        if r.possible_missed_wrap {
            slot.missed_wraps += 1;
        }
        Ok(r)
    }

    /// Read every counter now, updating wrap tracking. Call at least every [`crate::counter::keepalive_interval_s`] for
    /// wrapping counters (zeusd: every 30 s). The reads of devices with no counter are skipped.
    pub fn sample_counters(&mut self) -> Vec<CumulativeRead> {
        let now = self.clock.mono_ns();
        self.slots
            .iter_mut()
            .filter(|s| s.mode() == Mode::Counter)
            .map(|s| {
                let id = s.dev.info().id.clone();
                match Self::observe(s, now) {
                    Ok(r) => CumulativeRead { id, cumulative_uj: Some(r.cumulative_uj), generation: r.generation, error: None },
                    Err(e) => CumulativeRead { id, cumulative_uj: None, generation: 0, error: Some(e) },
                }
            })
            .collect()
    }

    /// Poll power on every device that has a power reading and append the sample to each open window.
    pub fn poll_power(&mut self) {
        if self.windows.is_empty() {
            return;
        }
        let now = self.clock.mono_ns();
        for (i, s) in self.slots.iter_mut().enumerate() {
            if s.dev.info().power_method.is_none() {
                continue;
            }
            if let Ok(mw) = s.dev.read_power_mw() {
                for w in self.windows.values_mut() {
                    w.samples[i].push(PowerSample { t_ns: now, mw });
                }
            }
        }
    }

    pub fn begin_window(&mut self, key: &str) -> MResult<()> {
        if self.windows.contains_key(key) {
            return Err(MeterError::InvalidState(format!("window '{key}' is already open")));
        }
        let now = self.clock.mono_ns();
        let unix = self.clock.unix_ns();
        let mut start = Vec::new();
        let mut start_missed = Vec::new();
        let mut samples = vec![Vec::new(); self.slots.len()];
        for (i, s) in self.slots.iter_mut().enumerate() {
            let r = match s.mode() {
                Mode::Counter => Self::observe(s, now).map(Some),
                Mode::Power => Ok(None),
                Mode::Unavailable => Err("unavailable".to_string()),
            };
            start.push(r);
            start_missed.push(s.missed_wraps);
            if s.dev.info().power_method.is_some() {
                if let Ok(mw) = s.dev.read_power_mw() {
                    samples[i].push(PowerSample { t_ns: now, mw });
                }
            }
        }
        self.windows.insert(key.to_string(), Window { start_mono: now, start_unix: unix, start, start_missed, samples });
        Ok(())
    }

    /// Drop a window without measuring (zeus `end_window(cancel=True)`).
    pub fn cancel_window(&mut self, key: &str) -> MResult<()> {
        self.windows.remove(key).map(|_| ()).ok_or_else(|| MeterError::InvalidState(format!("window '{key}' is not open")))
    }

    pub fn end_window(&mut self, key: &str) -> MResult<Measurement> {
        if !self.windows.contains_key(key) {
            return Err(MeterError::InvalidState(format!("window '{key}' is not open")));
        }
        // Final reads first, back to back, before any bookkeeping (docs/research/zeus.md 6.2).
        let now = self.clock.mono_ns();
        let unix = self.clock.unix_ns();
        let mut ends = Vec::new();
        let mut last_power = Vec::new();
        for s in self.slots.iter_mut() {
            ends.push(match s.mode() {
                Mode::Counter => Self::observe(s, now).map(Some),
                Mode::Power => Ok(None),
                Mode::Unavailable => Err("unavailable".to_string()),
            });
            last_power.push(if s.dev.info().power_method.is_some() { s.dev.read_power_mw().ok() } else { None });
        }
        let mut w = self.windows.remove(key).expect("checked above");
        for (i, p) in last_power.iter().enumerate() {
            if let Some(mw) = p {
                w.samples[i].push(PowerSample { t_ns: now, mw: *mw });
            }
        }
        let wall_s = now.saturating_sub(w.start_mono) as f64 / 1e9;
        let mut devices = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            devices.push(self.device_result(s, &w, i, &ends[i], last_power[i], now, wall_s));
        }
        Ok(Measurement { start_unix_ns: w.start_unix, end_unix_ns: unix, wall_s, devices })
    }

    #[allow(clippy::too_many_arguments)]
    fn device_result(
        &self,
        s: &Slot,
        w: &Window,
        i: usize,
        end: &Result<Option<CounterReading>, String>,
        last_power_mw: Option<u32>,
        now: u64,
        wall_s: f64,
    ) -> DeviceEnergy {
        let info = s.dev.info();
        let mut d = DeviceEnergy {
            id: info.id.clone(),
            name: info.name.clone(),
            kind: info.kind,
            scope: info.scope,
            sharing: info.sharing,
            method: None,
            joules: None,
            raw_start: None,
            raw_end: None,
            wraps: 0,
            counter_reset: false,
            counter_trusted: info.counter_trusted,
            update_period_ms: info.update_period_ms,
            power_coverage: None,
            flags: vec![],
        };
        if wall_s < self.opts.min_window_s {
            d.flags.push("short_window".into());
        }
        if info.sharing != Sharing::Exclusive {
            d.flags.push("shared_device".into());
        }
        if info.scope == Scope::Module {
            d.flags.push("module_scope_includes_cpu".into());
        }
        let integrate = |d: &mut DeviceEnergy, method: Method| match trapezoid(&w.samples[i], w.start_mono, now, self.opts.edge_policy) {
            Ok(r) => {
                d.method = Some(method);
                d.joules = Some(r.joules);
                d.power_coverage = Some(r.coverage());
                if r.coverage() < self.opts.min_power_coverage {
                    d.flags.push("power_samples_sparse".into());
                }
                if r.edges_held {
                    d.flags.push("edges_held".into());
                }
            }
            Err(e) => d.flags.push(format!("read_failed:{e}")),
        };
        match (&w.start[i], end) {
            (Err(e), _) | (_, Err(e)) => {
                d.flags.push(if e == "unavailable" { "unavailable".to_string() } else { format!("read_failed:{e}") });
            }
            (Ok(None), Ok(None)) => match info.power_method {
                Some(m) => integrate(&mut d, m),
                None => d.flags.push("unavailable".into()),
            },
            (Ok(Some(a)), Ok(Some(b))) => {
                d.raw_start = Some(a.raw);
                d.raw_end = Some(b.raw);
                d.wraps = b.wraps.saturating_sub(a.wraps);
                if s.missed_wraps > w.start_missed[i] {
                    d.flags.push("possible_missed_wrap".into());
                }
                if a.generation != b.generation {
                    d.counter_reset = true;
                    d.flags.push("counter_reset".into());
                    if let Some(m) = info.power_method {
                        integrate(&mut d, m);
                        if d.valid() {
                            d.flags.push("fell_back_to_power_integral".into());
                        }
                    }
                } else {
                    d.method = Some(info.counter_method);
                    let j = (b.cumulative_uj - a.cumulative_uj.min(b.cumulative_uj)) as f64 / 1e6;
                    d.joules = Some(j);
                    if j == 0.0 {
                        d.flags.push("zero_energy".into());
                        if info.update_period_ms.is_some_and(|p| wall_s * 1000.0 < p as f64) {
                            d.flags.push("below_counter_resolution".into());
                        }
                        if self.opts.approx_instant_energy {
                            if let (Some(mw), Some(m)) = (last_power_mw, info.power_method) {
                                d.joules = Some(mw as f64 / 1000.0 * wall_s);
                                d.method = Some(m);
                                d.flags.push("approx_instant_energy".into());
                            }
                        }
                    }
                }
            }
            _ => d.flags.push("read_failed:inconsistent window state".into()),
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::FakeClock;
    use crate::device::{CounterSpec, DeviceInfo, FakeDevice};

    fn counter_dev(id: &str, unit_uj: u64, max: Option<u64>, raw: &[u64]) -> Box<dyn PowerDevice> {
        let mut i = DeviceInfo::simple(id, DeviceKind::Gpu, Scope::Gpu);
        i.counter = Some(CounterSpec { unit_uj, max_raw: max });
        i.counter_method = Method::NvmlTotalEnergy;
        i.power_method = Some(Method::NvmlPowerIntegral);
        i.update_period_ms = Some(100);
        Box::new(FakeDevice::new(i).with_energy(raw).with_power_mw(&[200_000]))
    }

    fn meter(devs: Vec<Box<dyn PowerDevice>>, clock: &FakeClock) -> Meter {
        Meter::new(devs, Arc::new(clock.clone()), MeterOptions::default())
    }

    #[test]
    fn counter_window_is_end_minus_start_in_joules() {
        let clock = FakeClock::new(1_700_000_000_000_000_000);
        // mJ counter: 10 000 mJ at begin, 15 500 mJ at end = 5.5 J over 2 s.
        let mut m = meter(vec![counter_dev("g0", 1000, None, &[10_000, 15_500])], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(2.0);
        let r = m.end_window("w").unwrap();
        assert!((r.wall_s - 2.0).abs() < 1e-9);
        let d = &r.devices[0];
        assert_eq!((d.joules, d.method, d.raw_start, d.raw_end), (Some(5.5), Some(Method::NvmlTotalEnergy), Some(10_000), Some(15_500)));
        assert!(d.flags.is_empty(), "{:?}", d.flags);
        assert_eq!(r.end_unix_ns - r.start_unix_ns, 2_000_000_000);
        assert!((r.total_joules() - 5.5).abs() < 1e-12);
    }

    #[test]
    fn concurrent_named_windows_and_duplicate_keys() {
        let clock = FakeClock::new(0);
        let mut m = meter(vec![counter_dev("g0", 1000, None, &[0, 1000, 3000, 6000])], &clock);
        m.begin_window("outer").unwrap(); // read 0
        clock.advance_s(1.0);
        m.begin_window("inner").unwrap(); // read 1000
        assert!(m.begin_window("inner").is_err());
        clock.advance_s(1.0);
        let inner = m.end_window("inner").unwrap(); // read 3000: inner = 2 J
        clock.advance_s(1.0);
        let outer = m.end_window("outer").unwrap(); // read 6000: outer = 6 J
        assert_eq!((inner.total_joules(), outer.total_joules()), (2.0, 6.0));
        assert!(m.end_window("outer").is_err());
        assert!(m.open_windows().is_empty());
    }

    #[test]
    fn cancel_returns_nothing_and_frees_the_key() {
        let clock = FakeClock::new(0);
        let mut m = meter(vec![counter_dev("g0", 1000, None, &[0, 0, 0])], &clock);
        m.begin_window("w").unwrap();
        m.cancel_window("w").unwrap();
        assert!(m.cancel_window("w").is_err());
        m.begin_window("w").unwrap();
    }

    #[test]
    fn rapl_wrap_inside_a_window_is_compensated_and_reported() {
        let clock = FakeClock::new(0);
        let mut i = DeviceInfo::simple("rapl:0", DeviceKind::CpuPackage, Scope::Package);
        i.counter = Some(CounterSpec { unit_uj: 1, max_raw: Some(1_000_000) });
        i.counter_method = Method::RaplEnergyUj;
        // 900 000 uJ -> wraps -> 100 000 uJ : delta = 200 000 uJ = 0.2 J
        let mut m = meter(vec![Box::new(FakeDevice::new(i).with_energy(&[900_000, 100_000]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        let d = &m.end_window("w").unwrap().devices[0];
        assert!((d.joules.unwrap() - 0.2).abs() < 1e-12);
        assert_eq!(d.wraps, 1);
    }

    #[test]
    fn counter_reset_invalidates_the_device_and_falls_back_to_power_samples() {
        let clock = FakeClock::new(0);
        // counter goes 9000 -> 50: a driver reload. Power polled at 100 W for 2 s = 200 J.
        let mut dev = DeviceInfo::simple("g0", DeviceKind::Gpu, Scope::Gpu);
        dev.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        dev.power_method = Some(Method::NvmlPowerIntegral);
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_energy(&[9_000, 50]).with_power_mw(&[100_000]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        m.poll_power();
        clock.advance_s(1.0);
        let d = &m.end_window("w").unwrap().devices[0];
        assert!(d.counter_reset && d.flags.contains(&"counter_reset".to_string()));
        assert!(d.flags.contains(&"fell_back_to_power_integral".to_string()));
        assert_eq!(d.method, Some(Method::NvmlPowerIntegral));
        assert!((d.joules.unwrap() - 200.0).abs() < 1e-9);
    }

    #[test]
    fn counter_reset_without_power_means_not_measured_not_zero() {
        let clock = FakeClock::new(0);
        let mut dev = DeviceInfo::simple("g0", DeviceKind::Gpu, Scope::Gpu);
        dev.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_energy(&[9_000, 50]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        let r = m.end_window("w").unwrap();
        assert_eq!(r.devices[0].joules, None);
        assert!(!r.devices[0].valid() && r.devices[0].counter_reset);
        assert_eq!(r.total_joules(), 0.0);
    }

    #[test]
    fn pre_volta_style_device_uses_trapezoid_power_integration() {
        let clock = FakeClock::new(0);
        let mut dev = DeviceInfo::simple("p100", DeviceKind::Gpu, Scope::Gpu);
        dev.power_method = Some(Method::NvmlPowerIntegral);
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_power_mw(&[100_000, 150_000, 200_000, 200_000]))], &clock);
        m.begin_window("w").unwrap(); // 100 W at t=0
        clock.advance_s(1.0);
        m.poll_power(); // 150 W at t=1
        clock.advance_s(1.0);
        m.poll_power(); // 200 W at t=2
        clock.advance_s(1.0);
        let r = m.end_window("w").unwrap(); // 200 W at t=3
                                            // trapezoids: (100+150)/2 + (150+200)/2 + 200 = 125 + 175 + 200 = 500 J
        let d = &r.devices[0];
        assert!((d.joules.unwrap() - 500.0).abs() < 1e-9);
        assert_eq!(d.method, Some(Method::NvmlPowerIntegral));
        assert_eq!(d.power_coverage, Some(1.0));
    }

    #[test]
    fn power_window_without_polling_uses_begin_and_end_samples() {
        let clock = FakeClock::new(0);
        let mut dev = DeviceInfo::simple("p", DeviceKind::Gpu, Scope::Gpu);
        dev.power_method = Some(Method::NvmlPowerIntegral);
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_power_mw(&[100_000]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(10.0);
        let r = m.end_window("w").unwrap();
        assert_eq!(r.devices[0].power_coverage, Some(1.0));
        assert!((r.devices[0].joules.unwrap() - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn held_power_is_an_estimate_and_propagates_sparse_source_coverage() {
        // A generic host/node sensor, not an AI-specific device. The first and
        // final readings fail; only the middle two readings bracket time.
        struct MiddleOnly {
            info: DeviceInfo,
            reads: usize,
        }
        impl PowerDevice for MiddleOnly {
            fn info(&self) -> &DeviceInfo {
                &self.info
            }
            fn read_energy_raw(&mut self) -> MResult<u64> {
                Err(MeterError::Unsupported("fixture power only".into()))
            }
            fn read_power_mw(&mut self) -> MResult<u32> {
                self.reads += 1;
                match self.reads {
                    2 | 3 => Ok(100_000),
                    _ => Err(MeterError::Io("fixture missing edge".into())),
                }
            }
        }
        let clock = FakeClock::new(0);
        let mut info = DeviceInfo::simple("node", DeviceKind::Node, Scope::Node);
        info.power_method = Some(Method::Fake);
        let opts = MeterOptions { edge_policy: EdgePolicy::Hold, ..Default::default() };
        let mut m = Meter::new(vec![Box::new(MiddleOnly { info, reads: 0 })], Arc::new(clock.clone()), opts);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        m.poll_power();
        clock.advance_s(2.0);
        m.poll_power();
        clock.advance_s(1.0);
        let d = &m.end_window("w").unwrap().devices[0];
        assert_eq!((d.joules, d.power_coverage), (Some(400.0), Some(0.5)));
        assert!(d.flags.contains(&"edges_held".to_string()));
        assert!(d.flags.contains(&"power_samples_sparse".to_string()));
    }

    #[test]
    fn short_window_zero_energy_and_approx_instant_energy() {
        let clock = FakeClock::new(0);
        let mk = |approx| {
            let o = MeterOptions { approx_instant_energy: approx, ..Default::default() };
            Meter::new(vec![counter_dev("g0", 1000, None, &[5_000, 5_000])], Arc::new(clock.clone()), o)
        };
        let mut m = mk(false);
        m.begin_window("w").unwrap();
        clock.advance_s(0.05);
        let d = m.end_window("w").unwrap().devices.remove(0);
        assert_eq!(d.joules, Some(0.0));
        for f in ["short_window", "zero_energy", "below_counter_resolution"] {
            assert!(d.flags.contains(&f.to_string()), "{f} missing in {:?}", d.flags);
        }
        let mut m = mk(true);
        m.begin_window("w").unwrap();
        clock.advance_s(0.05);
        let d = m.end_window("w").unwrap().devices.remove(0);
        assert!((d.joules.unwrap() - 200.0 * 0.05).abs() < 1e-9); // 200 W x 0.05 s
        assert!(d.flags.contains(&"approx_instant_energy".to_string()));
    }

    #[test]
    fn a_failing_device_is_flagged_and_excluded_but_others_still_count() {
        let clock = FakeClock::new(0);
        let mut bad = DeviceInfo::simple("bad", DeviceKind::Gpu, Scope::Gpu);
        bad.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        let bad = FakeDevice::new(bad).with_energy_results(vec![Err(MeterError::Permission("no".into()))]);
        let mut m = meter(vec![counter_dev("ok", 1000, None, &[0, 2000]), Box::new(bad)], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        let r = m.end_window("w").unwrap();
        assert_eq!(r.devices[0].joules, Some(2.0));
        assert_eq!(r.devices[1].joules, None);
        assert!(r.devices[1].flags[0].starts_with("read_failed:"));
        assert_eq!(r.total_joules(), 2.0);
    }

    #[test]
    fn untrusted_counter_is_not_used() {
        let clock = FakeClock::new(0);
        let mut dev = DeviceInfo::simple("amd", DeviceKind::Gpu, Scope::Gpu);
        dev.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        dev.counter_trusted = false;
        dev.power_method = Some(Method::AmdsmiPowerIntegral);
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_energy(&[0, 999_999]).with_power_mw(&[50_000]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(2.0);
        let d = &m.end_window("w").unwrap().devices[0];
        assert_eq!(d.method, Some(Method::AmdsmiPowerIntegral));
        assert!((d.joules.unwrap() - 100.0).abs() < 1e-9);
    }

    #[test]
    fn device_with_nothing_is_unavailable() {
        let clock = FakeClock::new(0);
        let mut m = meter(vec![Box::new(FakeDevice::new(DeviceInfo::simple("x", DeviceKind::Soc, Scope::Node)))], &clock);
        m.begin_window("w").unwrap();
        let d = &m.end_window("w").unwrap().devices[0];
        assert_eq!((d.joules, d.flags.last().map(String::as_str)), (None, Some("unavailable")));
    }

    #[test]
    fn module_scope_and_shared_flags() {
        let clock = FakeClock::new(0);
        let mut dev = DeviceInfo::simple("gh", DeviceKind::Gpu, Scope::Module);
        dev.sharing = Sharing::Mps;
        dev.counter = Some(CounterSpec { unit_uj: 1000, max_raw: None });
        let mut m = meter(vec![Box::new(FakeDevice::new(dev).with_energy(&[0, 1000]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        let f = &m.end_window("w").unwrap().devices[0].flags;
        assert!(f.contains(&"shared_device".into()) && f.contains(&"module_scope_includes_cpu".into()));
    }

    #[test]
    fn sample_counters_keeps_wrap_tracking_continuous_between_windows() {
        let clock = FakeClock::new(0);
        let mut i = DeviceInfo::simple("rapl:0", DeviceKind::CpuPackage, Scope::Package);
        i.counter = Some(CounterSpec { unit_uj: 1, max_raw: Some(1000) });
        i.counter_method = Method::RaplEnergyUj;
        // reads: begin 900, keepalive 100 (wrap seen), end 300 => 400 uJ total, one wrap.
        let mut m = meter(vec![Box::new(FakeDevice::new(i).with_energy(&[900, 100, 300]))], &clock);
        m.begin_window("w").unwrap();
        clock.advance_s(1.0);
        let k = m.sample_counters();
        assert_eq!(k[0].cumulative_uj, Some(1100));
        clock.advance_s(1.0);
        let d = &m.end_window("w").unwrap().devices[0];
        assert!((d.joules.unwrap() - 400e-6).abs() < 1e-12);
        assert_eq!(d.wraps, 1);
    }
}
