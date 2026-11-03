//! Bridge to `cost_estimate`: Zeus decisions fed by measured energy, and Zeus's cost read off an `Estimate`.
//!
//! - [`training_result_from_record`]: an `EnergyRecord` becomes the energy/time of a bandit report, but only when it is a
//!   measurement. A modelled number must not teach the bandit.
//! - [`attach_energy`]: put a record's energy on an `Estimate` (`Energy` in kWh, optionally kg CO2e), labelled measured or
//!   modelled, with the scope caveat in the provenance (never wall-socket energy).
//! - [`zeus_cost_of`]: the paper's energy-time cost of an `Estimate`, when both its time and energy are known.
//! - [`ProfileEstimator`]: an `Estimator` that turns a JIT power profile into a time and energy estimate for a number of
//!   steps at the power limit the selector picks.

use crate::batch_size::TrainingResult;
use crate::cost::{zeus_cost, Res};
use crate::power_limit::{profile_to_text, PowerLimitMeasurement, Selector};
use crate::trial::TrialId;
use cost_estimate::energy::JOULES_PER_KWH;
use cost_estimate::estimate::{Energy, EnergyBasis};
use cost_estimate::{sha256_hex, Band, EnergyRecord, Estimate, Estimator, Fidelity, Method, Phase, PhaseTime, Query, Subject};

/// A bandit report from a measured record: `time = wall_s`, `energy = total_joules`. Records whose method is `model` or
/// `none` are refused.
pub fn training_result_from_record(trial: TrialId, rec: &EnergyRecord, metric: f64, current_epoch: u32) -> Res<TrainingResult> {
    if !rec.is_measured() {
        return Err(format!("energy record method '{}' is not a measurement; the optimiser only learns from measured energy", rec.method));
    }
    Ok(TrainingResult { trial, time_s: rec.wall_s, energy_j: rec.total_joules, metric, current_epoch })
}

/// `Energy` for an estimate from a record. `kg_co2e_per_kwh` is the grid factor to apply, if the caller has one.
pub fn energy_of_record(rec: &EnergyRecord, kg_co2e_per_kwh: Option<f64>) -> Res<Energy> {
    let kwh = Band::point(rec.kwh())?;
    let kg = match kg_co2e_per_kwh {
        Some(f) => Some(Band::point(rec.kwh() * f)?),
        None => None,
    };
    Ok(Energy { kwh, kg_co2e: kg, basis: if rec.is_measured() { EnergyBasis::Measured } else { EnergyBasis::Modelled } })
}

pub fn attach_energy(est: &mut Estimate, rec: &EnergyRecord, kg_co2e_per_kwh: Option<f64>) -> Res<()> {
    est.energy = Some(energy_of_record(rec, kg_co2e_per_kwh)?);
    est.provenance.assumptions.push(format!(
        "energy from an EnergyRecord (method {}, coverage [{}]); device-level energy, not wall-socket energy",
        rec.method,
        rec.coverage.join(", ")
    ));
    Ok(())
}

/// `eta * E + (1 - eta) * MaxPower * T` for an estimate's central values; `None` when either is unknown.
pub fn zeus_cost_of(est: &Estimate, eta: f64, max_power_w: f64) -> Option<f64> {
    let t = est.total_s?.p50;
    let e = est.energy.as_ref()?.kwh.p50 * JOULES_PER_KWH;
    Some(zeus_cost(e, t, eta, max_power_w))
}

/// Extrapolates a JIT profile (each window covered `profile_steps` steps) to `Query::total_steps` steps at the limit
/// `selector` picks. Linear extrapolation of a short window: labelled heuristic, uncalibrated, energy basis modelled.
pub struct ProfileEstimator {
    pub profile: Vec<PowerLimitMeasurement>,
    pub profile_steps: u32,
    pub selector: Selector,
}

impl Estimator for ProfileEstimator {
    fn name(&self) -> &str {
        "zeus-profile@0.1.0"
    }

    fn estimate(&self, q: &Query) -> cost_estimate::Res<Estimate> {
        if self.profile_steps == 0 {
            return Err("profile_steps must be positive".into());
        }
        let subject = q.subject.clone().unwrap_or(Subject {
            substrate: None,
            provider: String::new(),
            sku: String::new(),
            hardware: "cpu".into(),
            count: 1,
        });
        let mut e = Estimate::empty(subject, self.name(), Method::Heuristic);
        e.provenance.inputs_sha = Some(sha256_hex(profile_to_text(&self.profile).as_bytes()));
        let pl = self.selector.select(&self.profile)?;
        let m = self.profile.iter().find(|m| m.power_limit_w == pl).ok_or("selected limit missing from profile")?;
        e.provenance.assumptions.push(format!(
            "power limit {pl} W chosen by {:?} from {} profiled limits; each profile window covered {} steps and is extrapolated linearly",
            self.selector,
            self.profile.len(),
            self.profile_steps
        ));
        let Some(steps) = q.total_steps else {
            e.provenance.assumptions.push("no total_steps given, so no time or energy is claimed".into());
            return Ok(e);
        };
        let sps = m.time_s / self.profile_steps as f64;
        let total = steps as f64 * sps;
        e.step_s = Some(Band::point(sps)?);
        e.total_s = Some(Band::point(total)?);
        e.phases = vec![PhaseTime { phase: Phase::Run, seconds: total }];
        let joules = steps as f64 * m.energy_j / self.profile_steps as f64;
        e.energy = Some(Energy { kwh: Band::point(joules / JOULES_PER_KWH)?, kg_co2e: None, basis: EnergyBasis::Modelled });
        e.provenance.fidelity = Fidelity::Uncalibrated;
        e.provenance.assumptions.push("GPU energy only (profile windows are device energy), not wall-socket".into());
        e.validate()?;
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tid() -> TrialId {
        TrialId { batch_size: 32, number: 1 }
    }

    #[test]
    fn measured_record_becomes_a_training_result() {
        let rec = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 120.0, 36_000.0).unwrap();
        let r = training_result_from_record(tid(), &rec, 0.7, 3).unwrap();
        assert_eq!((r.time_s, r.energy_j, r.metric, r.current_epoch), (120.0, 36_000.0, 0.7, 3));
    }

    #[test]
    fn modelled_or_missing_energy_is_refused() {
        for m in ["model", "none"] {
            let rec = EnergyRecord::new(m, vec![], 1.0, 1.0).unwrap();
            assert!(training_result_from_record(tid(), &rec, 0.7, 1).is_err(), "{m}");
        }
    }

    #[test]
    fn energy_is_attached_in_kwh_with_basis_and_caveat() {
        let rec = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 100.0, 7.2e6).unwrap();
        let mut est = Estimate::empty(
            Subject { substrate: None, provider: String::new(), sku: String::new(), hardware: "cpu".into(), count: 1 },
            "t",
            Method::Measured,
        );
        attach_energy(&mut est, &rec, Some(0.5)).unwrap();
        let en = est.energy.as_ref().unwrap();
        assert_eq!((en.kwh.p50, en.kg_co2e.unwrap().p50, en.basis), (2.0, 1.0, EnergyBasis::Measured));
        assert!(est.provenance.assumptions[0].contains("not wall-socket"));
        let model = EnergyRecord::new("model", vec![], 1.0, 3.6e6).unwrap();
        assert_eq!(energy_of_record(&model, None).unwrap().basis, EnergyBasis::Modelled);
        est.validate().unwrap();
    }

    #[test]
    fn zeus_cost_of_an_estimate_needs_both_time_and_energy() {
        let rec = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 100.0, 3.6e6).unwrap();
        let mut est = Estimate::empty(
            Subject { substrate: None, provider: String::new(), sku: String::new(), hardware: "cpu".into(), count: 1 },
            "t",
            Method::Measured,
        );
        assert_eq!(zeus_cost_of(&est, 0.5, 250.0), None);
        attach_energy(&mut est, &rec, None).unwrap();
        assert_eq!(zeus_cost_of(&est, 0.5, 250.0), None, "time still unknown");
        est.total_s = Some(Band::point(100.0).unwrap());
        // 0.5 * 3.6e6 J + 0.5 * 250 W * 100 s
        assert!((zeus_cost_of(&est, 0.5, 250.0).unwrap() - (1.8e6 + 12_500.0)).abs() < 1e-6);
    }

    #[test]
    fn profile_estimator_extrapolates_the_selected_limit() {
        let profile = vec![PowerLimitMeasurement::new(250, 4000.0, 20.0).unwrap(), PowerLimitMeasurement::new(150, 3000.0, 22.0).unwrap()];
        // 40 steps per window. eta 0.5, 1 GPU: cost(250) = 2000 + 0.5*250*20 = 4500; cost(150) = 1500 + 0.5*250*22 = 4250 -> 150 W.
        let est = ProfileEstimator { profile, profile_steps: 40, selector: Selector::ZeusCost { eta: 0.5, world_size: 1 } };
        let e = est.estimate(&Query { total_steps: Some(4000), ..Query::default() }).unwrap();
        assert!((e.step_s.unwrap().p50 - 0.55).abs() < 1e-12);
        assert!((e.total_s.unwrap().p50 - 2200.0).abs() < 1e-9);
        assert!((e.energy.as_ref().unwrap().kwh.p50 - 300_000.0 / 3.6e6).abs() < 1e-12);
        assert_eq!(e.energy.as_ref().unwrap().basis, EnergyBasis::Modelled);
        assert!(e.provenance.inputs_sha.is_some() && e.provenance.assumptions.iter().any(|a| a.contains("150 W")));
        assert_eq!(e.provenance.fidelity, Fidelity::Uncalibrated);
        // Without steps nothing is claimed.
        let none = est.estimate(&Query::default()).unwrap();
        assert!(none.total_s.is_none() && none.energy.is_none());
    }
}
