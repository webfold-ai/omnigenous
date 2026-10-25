//! Device vocabulary and the one trait every energy source implements (so tests use a fake device, hardware is optional).
//!
//! Units: raw counters are reported in their native ticks; [`CounterSpec::unit_uj`] converts ticks to microjoules.
//! NVML reports millijoules (unit 1000), RAPL microjoules (unit 1), AMD SMI is normalised to millijoules (unit 1000,
//! as zeusd does).

use crate::error::{MResult, MeterError};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceKind {
    Gpu,
    CpuPackage,
    Dram,
    Soc,
    Node,
}

/// What a reading covers. Never "wall socket": nothing in this crate reads PSU input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scope {
    Gpu,
    /// Whole module, e.g. Grace-Hopper superchip: includes the CPU (zeus warns about this).
    Module,
    Package,
    Dram,
    Node,
}

impl Scope {
    /// The name used in `EnergyRecord.coverage`.
    pub fn label(self) -> &'static str {
        match self {
            Scope::Gpu => "gpu",
            Scope::Module => "module",
            Scope::Package => "cpu_package",
            Scope::Dram => "dram",
            Scope::Node => "node",
        }
    }
}

/// Whether the energy of this device can be attributed to one tenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sharing {
    Exclusive,
    /// MIG slices: NVML cannot measure them (zeus refuses MIG).
    Mig,
    Mps,
    TimeSliced,
}

/// How a device's cumulative counter behaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterSpec {
    /// Microjoules per raw tick.
    pub unit_uj: u64,
    /// `Some(m)`: the counter wraps to 0 after reaching `m` (RAPL `max_energy_range_uj`), cumulative is `raw + wraps*m`
    /// as in zeusd. `None`: the counter never wraps (NVML since driver load), a decrease means a reset.
    pub max_raw: Option<u64>,
}

/// How energy was obtained. The label goes into `EnergyRecord.method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Method {
    NvmlTotalEnergy,
    NvmlPowerIntegral,
    AmdsmiEnergy,
    AmdsmiPowerIntegral,
    RaplEnergyUj,
    /// Test doubles and anything else that is not one of the above.
    Fake,
}

impl Method {
    pub fn label(self) -> &'static str {
        match self {
            Method::NvmlTotalEnergy => "nvml_total_energy",
            Method::NvmlPowerIntegral => "nvml_power_integral",
            Method::AmdsmiEnergy => "amdsmi_energy",
            Method::AmdsmiPowerIntegral => "amdsmi_power_integral",
            Method::RaplEnergyUj => "rapl_energy_uj",
            Method::Fake => "fake_device",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    /// UUID, PCI address or `rapl:<package>[:dram]`. Unique within a meter.
    pub id: String,
    pub name: String,
    pub kind: DeviceKind,
    pub scope: Scope,
    pub sharing: Sharing,
    /// `None`: no cumulative counter (pre-Volta GPUs, AMD counter that failed validation).
    pub counter: Option<CounterSpec>,
    pub counter_method: Method,
    /// `None`: no power reading, so no integration fallback.
    pub power_method: Option<Method>,
    /// False when the counter exists but failed a self-test (AMD ratio check): do not use it.
    pub counter_trusted: bool,
    /// Counter or power refresh period, when known. NVIDIA power fields refresh at most about 10 Hz.
    pub update_period_ms: Option<u32>,
    /// Board power ceiling, used for the wrap-period risk check. `None` skips the check.
    pub max_power_w: Option<f64>,
}

impl DeviceInfo {
    pub fn simple(id: &str, kind: DeviceKind, scope: Scope) -> DeviceInfo {
        DeviceInfo {
            id: id.to_string(),
            name: id.to_string(),
            kind,
            scope,
            sharing: Sharing::Exclusive,
            counter: None,
            counter_method: Method::Fake,
            power_method: None,
            counter_trusted: true,
            update_period_ms: None,
            max_power_w: None,
        }
    }
}

/// One energy source: a GPU, a RAPL zone, a fake. Reads take `&mut self` because vendor handles are not shared.
pub trait PowerDevice: Send {
    fn info(&self) -> &DeviceInfo;

    /// The raw cumulative counter in native ticks.
    fn read_energy_raw(&mut self) -> MResult<u64> {
        Err(MeterError::Unsupported(format!("{}: no cumulative energy counter", self.info().id)))
    }

    /// Instantaneous (or short-average) power in milliwatts.
    fn read_power_mw(&mut self) -> MResult<u32> {
        Err(MeterError::Unsupported(format!("{}: no power reading", self.info().id)))
    }
}

/// A scripted device for tests and for examples of the trait: every read pops the next value, the last one repeats.
pub struct FakeDevice {
    info: DeviceInfo,
    energy: Vec<MResult<u64>>,
    power: Vec<MResult<u32>>,
    e_idx: usize,
    p_idx: usize,
}

impl FakeDevice {
    pub fn new(info: DeviceInfo) -> FakeDevice {
        FakeDevice { info, energy: vec![], power: vec![], e_idx: 0, p_idx: 0 }
    }

    pub fn with_energy(mut self, raw: &[u64]) -> FakeDevice {
        self.energy = raw.iter().map(|x| Ok(*x)).collect();
        self
    }

    pub fn with_energy_results(mut self, r: Vec<MResult<u64>>) -> FakeDevice {
        self.energy = r;
        self
    }

    pub fn with_power_mw(mut self, mw: &[u32]) -> FakeDevice {
        self.power = mw.iter().map(|x| Ok(*x)).collect();
        self
    }
}

fn next<T: Clone>(v: &[T], i: &mut usize) -> Option<T> {
    let out = v.get(*i).or_else(|| v.last()).cloned();
    *i += 1;
    out
}

impl PowerDevice for FakeDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn read_energy_raw(&mut self) -> MResult<u64> {
        next(&self.energy, &mut self.e_idx).unwrap_or_else(|| Err(MeterError::Unsupported("fake: no energy script".into())))
    }

    fn read_power_mw(&mut self) -> MResult<u32> {
        next(&self.power, &mut self.p_idx).unwrap_or_else(|| Err(MeterError::Unsupported("fake: no power script".into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_repeats_last_value_and_defaults_to_unsupported() {
        let mut d = FakeDevice::new(DeviceInfo::simple("g0", DeviceKind::Gpu, Scope::Gpu)).with_energy(&[1, 2]);
        assert_eq!((d.read_energy_raw(), d.read_energy_raw(), d.read_energy_raw()), (Ok(1), Ok(2), Ok(2)));
        assert!(matches!(d.read_power_mw(), Err(MeterError::Unsupported(_))));
    }

    #[test]
    fn scope_labels_are_the_coverage_vocabulary() {
        assert_eq!(Scope::Package.label(), "cpu_package");
        assert_eq!(Method::RaplEnergyUj.label(), "rapl_energy_uj");
    }
}
