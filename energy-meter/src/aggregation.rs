//! Strict energy aggregation across an independently reviewed physical roster.
//! This validates supplied coordinates and disjoint domain membership; it does
//! not verify inventory authority, authenticate the source, or establish
//! wall-socket/tenant attribution. Keep the original Measurement and roster
//! as evidence. Never infer physical disjointness from a device's type alone.

use crate::device::{DeviceKind, Method, Scope, Sharing};
use crate::window::{DeviceEnergy, Measurement};
use std::collections::{BTreeMap, BTreeSet};

const MAX_DEVICES: usize = 4096;
const MAX_DOMAINS: usize = 16_384;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EnergySource<'a> {
    pub scope_id: &'a str,
    pub source_id: &'a str,
    pub source_revision: &'a str,
}

/// One sensor in the reviewed inventory. Each domain identifies a disjoint
/// physical leaf in the SAME inventory revision; a module/node sensor lists
/// every covered leaf, not just its aggregate name. Caller must derive these
/// leaves from actual inventory/topology and verify its provenance.
#[derive(Clone, Copy, Debug)]
pub struct ExpectedEnergyDevice<'a> {
    pub id: &'a str,
    pub kind: DeviceKind,
    pub scope: Scope,
    pub sharing: Sharing,
    pub physical_domains: &'a [&'a str],
}

/// Scope and exact original collection interval authorized by the caller.
/// `inventory_ref` is an independently verified immutable inventory reference,
/// not a credential. Wall-clock labels and monotonic duration are independent;
/// never recompute the latter from clock-adjustable UTC labels.
#[derive(Clone, Copy, Debug)]
pub struct ReviewedEnergyRoster<'a> {
    pub source: EnergySource<'a>,
    pub inventory_ref: &'a str,
    pub start_unix_ns: u64,
    pub end_unix_ns: u64,
    pub wall_s: f64,
    pub devices: &'a [ExpectedEnergyDevice<'a>],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregateQuality {
    CounterDelta,
    /// Full source-bracketed integral, still a sampled estimate.
    SampledEstimate,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregationFailure {
    InvalidRoster,
    SourceMismatch,
    IntervalMismatch,
    ScopeMismatch,
    OverlappingCoverage,
    IncompleteObservation,
    /// Report carries unopened-device notes; scope cannot be presumed complete.
    IncompleteReport,
    UnqualifiedObservation,
    NonFiniteTotal,
}

/// No partial numeric total on failure. This amount is only for the reviewed
/// scope and original interval, not a facility total, tenant attribution,
/// invoice, emissions, or evidence of a physical wall-socket measurement.
#[derive(Debug)]
pub struct QualifiedEnergyTotal<'a> {
    roster: &'a ReviewedEnergyRoster<'a>,
    measurement: &'a Measurement,
    joules: f64,
    quality: AggregateQuality,
}
impl<'a> QualifiedEnergyTotal<'a> {
    pub fn joules(&self) -> f64 {
        self.joules
    }
    pub fn quality(&self) -> AggregateQuality {
        self.quality
    }
    pub fn roster(&self) -> &'a ReviewedEnergyRoster<'a> {
        self.roster
    }
    pub fn measurement(&self) -> &'a Measurement {
        self.measurement
    }
}

pub(crate) fn identity(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && s.trim() == s && !s.chars().any(char::is_control)
}

fn observation(d: &DeviceEnergy) -> Result<(f64, AggregateQuality), AggregationFailure> {
    use AggregationFailure::*;
    let j = d.joules.ok_or(IncompleteObservation)?;
    if !j.is_finite() || j < 0.0 {
        return Err(UnqualifiedObservation);
    }
    let method = d.method.ok_or(IncompleteObservation)?;
    let quality = match method {
        Method::NvmlTotalEnergy | Method::AmdsmiEnergy | Method::RaplEnergyUj
            if d.counter_trusted && !d.counter_reset && d.raw_start.is_some() && d.raw_end.is_some() && d.power_coverage.is_none() =>
        {
            AggregateQuality::CounterDelta
        }
        Method::NvmlPowerIntegral | Method::AmdsmiPowerIntegral if d.power_coverage == Some(1.0) => AggregateQuality::SampledEstimate,
        _ => return Err(UnqualifiedObservation),
    };
    // Preserve qualified measurement flags; do not silently admit unknown
    // accuracy indicators. Sharing is physical coverage, not tenant ownership.
    if d.flags.len() > 16
        || d.flags.iter().any(|flag| match flag.as_str() {
            "shared_device" | "module_scope_includes_cpu" | "zero_energy" => false,
            "counter_reset" | "fell_back_to_power_integral" => quality != AggregateQuality::SampledEstimate,
            _ => true,
        })
    {
        return Err(UnqualifiedObservation);
    }
    Ok((j, quality))
}

impl Measurement {
    /// Only aggregate exactly one source window with the entire reviewed
    /// device roster. `observed_source` must be independently authenticated;
    /// it is not recovered from this unlabelled Measurement structure.
    pub fn qualify_total<'a>(
        &'a self,
        observed_source: EnergySource<'_>,
        roster: &'a ReviewedEnergyRoster<'a>,
    ) -> Result<QualifiedEnergyTotal<'a>, AggregationFailure> {
        use AggregationFailure::*;
        let expected = roster.source;
        if !identity(expected.scope_id)
            || !identity(expected.source_id)
            || !identity(expected.source_revision)
            || !identity(roster.inventory_ref)
            || roster.devices.is_empty()
            || roster.devices.len() > MAX_DEVICES
        {
            return Err(InvalidRoster);
        }
        if observed_source != expected {
            return Err(SourceMismatch);
        }
        if roster.end_unix_ns <= roster.start_unix_ns
            || !roster.wall_s.is_finite()
            || roster.wall_s <= 0.0
            || self.start_unix_ns != roster.start_unix_ns
            || self.end_unix_ns != roster.end_unix_ns
            || self.wall_s != roster.wall_s
        {
            return Err(IntervalMismatch);
        }
        let mut remaining = BTreeMap::new();
        let mut covered = BTreeSet::new();
        // Scope proof is the explicit physical leaf set, not a guess from
        // GPU/package/module/node labels (which can overlap).
        let mut domains = 0usize;
        for device in roster.devices {
            if !identity(device.id) || device.physical_domains.is_empty() || remaining.insert(device.id, (device, None)).is_some() {
                return Err(InvalidRoster);
            }
            domains = domains.checked_add(device.physical_domains.len()).ok_or(InvalidRoster)?;
            if domains > MAX_DOMAINS {
                return Err(InvalidRoster);
            }
            for domain in device.physical_domains {
                if !identity(domain) {
                    return Err(InvalidRoster);
                }
                if !covered.insert(*domain) {
                    return Err(OverlappingCoverage);
                }
            }
        }
        if self.devices.len() != roster.devices.len() {
            return Err(IncompleteObservation);
        }
        for d in &self.devices {
            let (matching, observed) = remaining.get_mut(d.id.as_str()).ok_or(ScopeMismatch)?;
            if observed.is_some() || (d.kind, d.scope, d.sharing) != (matching.kind, matching.scope, matching.sharing) {
                return Err(ScopeMismatch);
            }
            *observed = Some(observation(d)?);
        }
        // Canonical sensor order keeps finite floating-point accumulation
        // independent of source vector arrival order.
        let mut total = 0.0_f64;
        let mut quality = AggregateQuality::CounterDelta;
        for (_, observed) in remaining.into_values() {
            let (j, q) = observed.ok_or(IncompleteObservation)?;
            if q == AggregateQuality::SampledEstimate {
                quality = q;
            }
            total += j;
            if !total.is_finite() {
                return Err(NonFiniteTotal);
            }
        }
        Ok(QualifiedEnergyTotal { roster, measurement: self, joules: total, quality })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: EnergySource<'static> =
        EnergySource { scope_id: "fixture-scope", source_id: "fixture-meter", source_revision: "fixture-revision" };
    fn dev(id: &str, kind: DeviceKind, scope: Scope, method: Method, j: f64) -> DeviceEnergy {
        DeviceEnergy {
            id: id.into(),
            name: id.into(),
            kind,
            scope,
            sharing: Sharing::Exclusive,
            method: Some(method),
            joules: Some(j),
            raw_start: Some(0),
            raw_end: Some(1),
            wraps: 0,
            counter_reset: false,
            counter_trusted: true,
            update_period_ms: None,
            power_coverage: None,
            flags: vec![],
        }
    }
    fn expected<'a>(id: &'a str, kind: DeviceKind, scope: Scope, physical_domains: &'a [&'a str]) -> ExpectedEnergyDevice<'a> {
        ExpectedEnergyDevice { id, kind, scope, sharing: Sharing::Exclusive, physical_domains }
    }
    fn measured(devices: Vec<DeviceEnergy>) -> Measurement {
        Measurement { start_unix_ns: 10, end_unix_ns: 20, wall_s: 2.5, devices }
    }
    fn roster<'a>(devices: &'a [ExpectedEnergyDevice<'a>]) -> ReviewedEnergyRoster<'a> {
        ReviewedEnergyRoster {
            source: SOURCE,
            inventory_ref: "fixture-inventory",
            start_unix_ns: 10,
            end_unix_ns: 20,
            wall_s: 2.5,
            devices,
        }
    }
    fn reason(m: &Measurement, r: &ReviewedEnergyRoster<'_>) -> AggregationFailure {
        m.qualify_total(SOURCE, r).unwrap_err()
    }

    #[test]
    fn exact_disjoint_roster_yields_only_scoped_counter_total() {
        let devices = [
            expected("gpu", DeviceKind::Gpu, Scope::Gpu, &["gpu-leaf"]),
            expected("cpu", DeviceKind::CpuPackage, Scope::Package, &["cpu-leaf"]),
        ];
        let m = measured(vec![
            dev("gpu", DeviceKind::Gpu, Scope::Gpu, Method::NvmlTotalEnergy, 10.0),
            dev("cpu", DeviceKind::CpuPackage, Scope::Package, Method::RaplEnergyUj, 20.0),
        ]);
        let roster = roster(&devices);
        let total = m.qualify_total(SOURCE, &roster).unwrap();
        assert_eq!(
            (total.joules(), total.quality(), total.roster().inventory_ref),
            (30.0, AggregateQuality::CounterDelta, "fixture-inventory")
        );
        assert_eq!(reason(&measured(vec![m.devices[0].clone()]), &roster), AggregationFailure::IncompleteObservation);
        assert_eq!(reason(&measured(vec![m.devices[0].clone(), m.devices[0].clone()]), &roster), AggregationFailure::ScopeMismatch);
        assert_eq!(m.qualify_total(EnergySource { scope_id: "other", ..SOURCE }, &roster).unwrap_err(), AggregationFailure::SourceMismatch);
        assert_eq!(reason(&Measurement { end_unix_ns: 21, ..m.clone() }, &roster), AggregationFailure::IntervalMismatch);
        assert_eq!(reason(&Measurement { wall_s: 2.6, ..m.clone() }, &roster), AggregationFailure::IntervalMismatch);
    }

    #[test]
    fn module_node_and_package_overlap_not_a_total() {
        for (kind, scope, leaves) in [
            (DeviceKind::Gpu, Scope::Module, &["gpu-leaf", "cpu-leaf"][..]),
            (DeviceKind::Node, Scope::Node, &["cpu-leaf", "gpu-leaf", "other-leaf"][..]),
        ] {
            let devices =
                [expected("aggregate", kind, scope, leaves), expected("cpu", DeviceKind::CpuPackage, Scope::Package, &["cpu-leaf"])];
            let m = measured(vec![
                dev("aggregate", kind, scope, Method::NvmlTotalEnergy, 50.0),
                dev("cpu", DeviceKind::CpuPackage, Scope::Package, Method::RaplEnergyUj, 20.0),
            ]);
            assert_eq!(m.total_joules(), 70.0); // legacy raw device sum, NOT physical total
            assert_eq!(reason(&m, &roster(&devices)), AggregationFailure::OverlappingCoverage);
        }
    }

    #[test]
    fn absent_scope_and_uncertain_device_never_become_zero_or_total() {
        let devs = [expected("cpu", DeviceKind::CpuPackage, Scope::Package, &["cpu-leaf"])];
        let r = roster(&devs);
        let d = dev("cpu", DeviceKind::CpuPackage, Scope::Package, Method::RaplEnergyUj, 0.0);
        assert_eq!(measured(vec![d.clone()]).qualify_total(SOURCE, &r).unwrap().joules(), 0.0);
        for bad in [
            DeviceEnergy { joules: None, ..d.clone() },
            DeviceEnergy { joules: Some(f64::NAN), ..d.clone() },
            DeviceEnergy { flags: vec!["possible_missed_wrap".into()], ..d.clone() },
            DeviceEnergy { flags: vec!["below_counter_resolution".into()], ..d.clone() },
            DeviceEnergy { flags: vec!["new_unknown_flag".into()], ..d.clone() },
            DeviceEnergy { method: Some(Method::Fake), ..d.clone() },
            DeviceEnergy { scope: Scope::Node, ..d.clone() },
        ] {
            assert!(measured(vec![bad]).qualify_total(SOURCE, &r).is_err());
        }
        assert_eq!(
            reason(&measured(vec![d]), &roster(&[expected("cpu", DeviceKind::CpuPackage, Scope::Package, &[])])),
            AggregationFailure::InvalidRoster
        );
    }

    #[test]
    fn full_bracketed_power_is_labelled_estimate_but_held_coverage_is_refused() {
        let devs = [expected("gpu", DeviceKind::Gpu, Scope::Gpu, &["gpu-leaf"])];
        let r = roster(&devs);
        let d = DeviceEnergy { power_coverage: Some(1.0), ..dev("gpu", DeviceKind::Gpu, Scope::Gpu, Method::NvmlPowerIntegral, 400.0) };
        let m = measured(vec![d.clone()]);
        assert_eq!(m.qualify_total(SOURCE, &r).unwrap().quality(), AggregateQuality::SampledEstimate);
        assert_eq!(
            reason(&measured(vec![DeviceEnergy { power_coverage: Some(0.5), ..d.clone() }]), &r),
            AggregationFailure::UnqualifiedObservation
        );
        assert_eq!(
            reason(&measured(vec![DeviceEnergy { flags: vec!["edges_held".into()], ..d }]), &r),
            AggregationFailure::UnqualifiedObservation
        );
    }
}
