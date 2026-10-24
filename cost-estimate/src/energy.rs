//! [`EnergyRecord`]: what a meter measured, as a hook for the later energy-meter crate. Schema 1, a subset of the
//! design in docs/research/zeus.md section 6.3. It never claims wall-socket energy: `coverage` says what was read.

use crate::wire::{arr, f, obj, s, TermExt, T};
use crate::Res;

#[derive(Clone, Debug, PartialEq)]
pub struct EnergyRecord {
    /// `nvml_total_energy`, `rapl_energy_uj`, `ipmi_dcmi`, ... or `model` for a value no meter produced.
    pub method: String,
    /// What was actually measured: `["gpu"]`, `["gpu", "cpu_package"]`.
    pub coverage: Vec<String>,
    pub wall_s: f64,
    pub total_joules: f64,
}

pub const JOULES_PER_KWH: f64 = 3.6e6;

impl EnergyRecord {
    pub fn new(method: &str, coverage: Vec<String>, wall_s: f64, total_joules: f64) -> Res<EnergyRecord> {
        if !(wall_s.is_finite() && wall_s >= 0.0 && total_joules.is_finite() && total_joules >= 0.0) {
            return Err("energy record: wall_s and total_joules must be finite and >= 0".into());
        }
        Ok(EnergyRecord { method: method.to_string(), coverage, wall_s, total_joules })
    }

    pub fn kwh(&self) -> f64 {
        self.total_joules / JOULES_PER_KWH
    }

    /// True when a meter produced it, as opposed to a model.
    pub fn is_measured(&self) -> bool {
        self.method != "model" && self.method != "none"
    }

    pub fn to_term(&self) -> T {
        obj()
            .with("method", s(&self.method))
            .with("coverage", arr(self.coverage.iter().map(s).collect()))
            .with("wall_s", f(self.wall_s))
            .with("total_joules", f(self.total_joules))
    }

    pub fn from_term(t: &T) -> Res<EnergyRecord> {
        EnergyRecord::new(
            t.get("method").and_then(|v| v.as_str()).ok_or("energy: missing method")?,
            t.get("coverage")
                .and_then(|v| v.as_arr())
                .ok_or("energy: missing coverage")?
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect(),
            t.get("wall_s").and_then(|v| v.as_f64()).ok_or("energy: missing wall_s")?,
            t.get("total_joules").and_then(|v| v.as_f64()).ok_or("energy: missing total_joules")?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kwh_and_round_trip() {
        let e = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 100.0, 7.2e6).unwrap();
        assert!((e.kwh() - 2.0).abs() < 1e-12);
        assert!(e.is_measured());
        assert_eq!(EnergyRecord::from_term(&e.to_term()).unwrap(), e);
        assert!(!EnergyRecord::new("model", vec![], 1.0, 1.0).unwrap().is_measured());
        assert!(EnergyRecord::new("x", vec![], -1.0, 1.0).is_err());
        assert!(EnergyRecord::new("x", vec![], 1.0, f64::NAN).is_err());
    }
}
