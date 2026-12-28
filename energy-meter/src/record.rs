//! From a [`Measurement`] to the record the rest of the repo speaks.
//!
//! [`EnergyReport`] is the full schema-1 record of docs/research/zeus.md section 6.3 (devices, flags, attribution,
//! window), written as JSON by a std-only writer (no serde). [`EnergyReport::to_record`] produces the smaller
//! `cost_estimate::EnergyRecord` (`method`, `coverage`, `wall_s`, `total_joules`) that estimates carry.
//!
//! Historical schema-1 totals are raw device sums, not qualified physical totals (sensors may overlap).
//! Use `EnergyReport::qualify_total` for a source-bound, disjoint scoped total.
//! In the historical report, only devices that were actually measured count toward `total_joules`; a device that failed is listed with
//! its flags and no joules; `coverage` lists the scopes measured and never claims wall-socket energy; when nothing
//! was measured, `method` is `"none"` and `total_joules` is 0 only because the record type needs a number, which
//! `EnergyRecord::is_measured` reports as unmeasured.
//!
//! Grid intensity (`grid`) is filled at join time, not at measure time (6.3), so it is not part of this record.

use crate::aggregation::{AggregationFailure, EnergySource, QualifiedEnergyTotal, ReviewedEnergyRoster};
use crate::device::Scope;
use crate::error::{MResult, MeterError};
use crate::window::{DeviceEnergy, Measurement};
use cost_estimate::EnergyRecord;
use std::collections::BTreeSet;
use std::fmt::Write;

pub const REPORT_SCHEMA: u32 = 1;
pub const ENERGY_LINE_PREFIX: &str = "PTYK_ENERGY ";

/// Who can claim the energy (docs/research/zeus.md 6.3 `attribution`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Attribution {
    /// Every measured device was exclusively the measured job's.
    ExclusiveDevice,
    /// At least one measured device is shared (MIG, MPS, time slicing, a RAPL package): energy is the device's, not the job's.
    SharedUnattributed,
}

impl Attribution {
    pub fn label(&self) -> &'static str {
        match self {
            Attribution::ExclusiveDevice => "exclusive_device",
            Attribution::SharedUnattributed => "shared_unattributed",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyReport {
    pub measurement: Measurement,
    /// Idle power sampled before the window, for the difference method. Optional.
    pub baseline_w: Option<f64>,
    /// Devices that were never opened (library missing, permission), with the reason.
    pub notes: Vec<String>,
}

pub(crate) fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Shortest text that reads back to the same f64, and JSON-legal (non-finite becomes null).
pub(crate) fn num(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".into()
    }
}

fn opt_num(x: Option<f64>) -> String {
    x.map_or("null".into(), num)
}

fn opt_u(x: Option<u64>) -> String {
    x.map_or("null".into(), |v| v.to_string())
}

fn arr(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(","))
}

impl EnergyReport {
    pub fn new(measurement: Measurement) -> EnergyReport {
        EnergyReport { measurement, baseline_w: None, notes: vec![] }
    }

    fn measured(&self) -> impl Iterator<Item = &DeviceEnergy> {
        self.measurement.devices.iter().filter(|d| d.valid())
    }

    /// Strict scoped aggregation. Unopened-device notes mean completeness
    /// has not been established; the old numeric schema must not mask them.
    pub fn qualify_total<'a>(
        &'a self,
        observed_source: EnergySource<'_>,
        roster: &'a ReviewedEnergyRoster<'a>,
    ) -> Result<QualifiedEnergyTotal<'a>, AggregationFailure> {
        if !self.notes.is_empty() {
            return Err(AggregationFailure::IncompleteReport);
        }
        self.measurement.qualify_total(observed_source, roster)
    }

    /// Legacy diagnostic raw sensor sum, not a disjoint-scope total.
    pub fn total_joules(&self) -> f64 {
        self.measurement.total_joules()
    }

    /// Conversion of the legacy raw sensor sum, not a billable quantity.
    pub fn total_kwh(&self) -> f64 {
        self.total_joules() / cost_estimate::energy::JOULES_PER_KWH
    }

    /// `"nvml_total_energy"`, or `"nvml_total_energy+rapl_energy_uj"` for a mix, or `"none"`.
    pub fn method(&self) -> String {
        let set: BTreeSet<&str> = self.measured().filter_map(|d| d.method).map(|m| m.label()).collect();
        if set.is_empty() {
            "none".into()
        } else {
            set.into_iter().collect::<Vec<_>>().join("+")
        }
    }

    /// Scopes actually measured, sorted and unique.
    pub fn coverage(&self) -> Vec<String> {
        let set: BTreeSet<Scope> = self.measured().map(|d| d.scope).collect();
        set.into_iter().map(|s| s.label().to_string()).collect()
    }

    pub fn attribution(&self) -> Attribution {
        if self.measured().all(|d| d.sharing == crate::device::Sharing::Exclusive) {
            Attribution::ExclusiveDevice
        } else {
            Attribution::SharedUnattributed
        }
    }

    /// Historical estimate bridge: the flat record cannot carry roster proof;
    /// do not use it as a qualified energy, billing or ESG record.
    pub fn to_record(&self) -> MResult<EnergyRecord> {
        EnergyRecord::new(&self.method(), self.coverage(), self.measurement.wall_s, self.total_joules()).map_err(MeterError::InvalidState)
    }

    /// Canonical-ish JSON: fixed key order, no whitespace, numbers as Rust prints them.
    pub fn to_json(&self) -> String {
        let m = &self.measurement;
        let devices = arr(m.devices.iter().map(|d| {
            format!(
                "{{\"id\":{},\"name\":{},\"kind\":{},\"scope\":{},\"method\":{},\"joules\":{},\"raw_start\":{},\"raw_end\":{},\"wraps\":{},\"counter_reset\":{},\"counter_trusted\":{},\"update_period_ms\":{},\"power_coverage\":{},\"flags\":{}}}",
                esc(&d.id),
                esc(&d.name),
                esc(&format!("{:?}", d.kind).to_lowercase()),
                esc(d.scope.label()),
                d.method.map_or("null".into(), |x| esc(x.label())),
                opt_num(d.joules),
                opt_u(d.raw_start),
                opt_u(d.raw_end),
                d.wraps,
                d.counter_reset,
                d.counter_trusted,
                opt_u(d.update_period_ms.map(u64::from)),
                opt_num(d.power_coverage),
                arr(d.flags.iter().map(|f| esc(f)))
            )
        }));
        format!(
            "{{\"schema\":{},\"method\":{},\"coverage\":{},\"window\":{{\"start_unix_ns\":{},\"end_unix_ns\":{},\"wall_s\":{}}},\"devices\":{},\"baseline_w\":{},\"total_joules\":{},\"total_kwh\":{},\"attribution\":{},\"notes\":{}}}",
            REPORT_SCHEMA,
            esc(&self.method()),
            arr(self.coverage().iter().map(|s| esc(s))),
            m.start_unix_ns,
            m.end_unix_ns,
            num(m.wall_s),
            devices,
            opt_num(self.baseline_w),
            num(self.total_joules()),
            num(self.total_kwh()),
            esc(self.attribution().label()),
            arr(self.notes.iter().map(|n| esc(n)))
        )
    }

    /// The stdout protocol line: `PTYK_ENERGY {json}`, next to the arm's `PTYK_METRICS {...}`.
    pub fn to_line(&self) -> String {
        format!("{ENERGY_LINE_PREFIX}{}", self.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{DeviceKind, Method, Sharing};
    use cost_estimate::wire::{parse_json, TermExt};

    fn dev(id: &str, scope: Scope, method: Option<Method>, joules: Option<f64>) -> DeviceEnergy {
        DeviceEnergy {
            id: id.into(),
            name: format!("name \"{id}\""),
            kind: DeviceKind::Gpu,
            scope,
            sharing: Sharing::Exclusive,
            method,
            joules,
            raw_start: Some(1),
            raw_end: Some(2),
            wraps: 0,
            counter_reset: false,
            counter_trusted: true,
            update_period_ms: Some(100),
            power_coverage: None,
            flags: vec!["a\"b".into()],
        }
    }

    fn report(devs: Vec<DeviceEnergy>) -> EnergyReport {
        EnergyReport::new(Measurement { start_unix_ns: 10, end_unix_ns: 20, wall_s: 2.5, devices: devs })
    }

    #[test]
    fn unopened_device_notes_withhold_qualified_total() {
        use crate::aggregation::ExpectedEnergyDevice;
        let source = EnergySource { scope_id: "fixture", source_id: "meter", source_revision: "r1" };
        let expected = [ExpectedEnergyDevice {
            id: "g0",
            kind: DeviceKind::Gpu,
            scope: Scope::Gpu,
            sharing: Sharing::Exclusive,
            physical_domains: &["gpu-leaf"],
        }];
        let roster = ReviewedEnergyRoster {
            source,
            inventory_ref: "fixture-inventory",
            start_unix_ns: 10,
            end_unix_ns: 20,
            wall_s: 2.5,
            devices: &expected,
        };
        let mut d = dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(300.0));
        d.flags.clear();
        let mut r = report(vec![d]);
        assert_eq!(r.qualify_total(source, &roster).unwrap().joules(), 300.0);
        r.notes.push("fixture unopened sensor".into());
        assert_eq!(r.qualify_total(source, &roster).unwrap_err(), AggregationFailure::IncompleteReport);
        assert_eq!(r.total_joules(), 300.0); // legacy raw diagnostic is preserved
    }

    #[test]
    fn totals_count_only_measured_devices() {
        let r = report(vec![
            dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(300.0)),
            dev("g1", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(200.0)),
            dev("bad", Scope::Gpu, None, None),
        ]);
        assert_eq!(r.total_joules(), 500.0);
        assert_eq!(r.method(), "nvml_total_energy");
        assert_eq!(r.coverage(), ["gpu"]);
        assert!((r.total_kwh() - 500.0 / 3.6e6).abs() < 1e-18);
        let rec = r.to_record().unwrap();
        assert_eq!((rec.method.as_str(), rec.total_joules, rec.wall_s), ("nvml_total_energy", 500.0, 2.5));
        assert!(rec.is_measured());
    }

    #[test]
    fn mixed_sources_join_methods_and_list_scopes_sorted() {
        let r = report(vec![
            dev("rapl:0", Scope::Package, Some(Method::RaplEnergyUj), Some(10.0)),
            dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(90.0)),
            dev("rapl:0:dram", Scope::Dram, Some(Method::RaplEnergyUj), Some(1.0)),
        ]);
        assert_eq!(r.method(), "nvml_total_energy+rapl_energy_uj");
        assert_eq!(r.coverage(), ["gpu", "cpu_package", "dram"]);
    }

    #[test]
    fn nothing_measured_is_method_none_and_not_measured() {
        let r = report(vec![dev("g0", Scope::Gpu, None, None)]);
        assert_eq!((r.method(), r.coverage().len()), ("none".to_string(), 0));
        assert!(!r.to_record().unwrap().is_measured());
        assert!(report(vec![]).to_record().is_ok());
    }

    #[test]
    fn shared_device_makes_the_energy_unattributed() {
        let mut d = dev("rapl:0", Scope::Package, Some(Method::RaplEnergyUj), Some(1.0));
        d.sharing = Sharing::TimeSliced;
        assert_eq!(report(vec![d]).attribution(), Attribution::SharedUnattributed);
        assert_eq!(
            report(vec![dev("g", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(1.0))]).attribution(),
            Attribution::ExclusiveDevice
        );
    }

    #[test]
    fn json_parses_with_the_repos_parser_and_escapes() {
        let mut r = report(vec![dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(1.5)), dev("x", Scope::Gpu, None, None)]);
        r.notes.push("nvml: line1\nline2 \\ \u{1}".into());
        r.baseline_w = Some(70.0);
        let j = r.to_json();
        let t = parse_json(&j).expect("valid JSON");
        assert_eq!(t.get("schema").and_then(|v| v.as_f64()), Some(1.0));
        assert_eq!(t.get("method").and_then(|v| v.as_str()), Some("nvml_total_energy"));
        assert_eq!(t.get("total_joules").and_then(|v| v.as_f64()), Some(1.5));
        assert_eq!(t.get("baseline_w").and_then(|v| v.as_f64()), Some(70.0));
        let devs = t.get("devices").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(devs.len(), 2);
        assert_eq!(devs[0].get("name").and_then(|v| v.as_str()), Some("name \"g0\""));
        assert!(devs[1].get("joules").map(|v| v.as_f64().is_none()).unwrap_or(false), "unknown joules must be null, not 0");
        assert!(r.to_line().starts_with("PTYK_ENERGY {"));
    }

    #[test]
    fn json_is_deterministic() {
        let r = report(vec![dev("g0", Scope::Gpu, Some(Method::NvmlTotalEnergy), Some(1.5))]);
        assert_eq!(r.to_json(), r.clone().to_json());
        assert!(r.to_json().starts_with("{\"schema\":1,\"method\":\"nvml_total_energy\""));
    }
}
