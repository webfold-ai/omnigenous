//! Results as `cost_estimate` types: `Energy` (a kWh [`Band`], optional kgCO2e band, and whether it was measured or
//! modelled), `EnergyRecord` (what a meter read) and `ExecOption` profiles built from records.
//!
//! The rule is the one `cost-estimate` states: unknown stays `None`, never zero, and a value no meter produced is labelled
//! [`EnergyBasis::Modelled`]. A frontier plan, a Chase run and a diagnosis' plateau are models; a steady-state window read
//! from a meter is a measurement.

use crate::carbon::ChaseRun;
use crate::inference::{ConfigPoint, LlmReport, LlmRun, J_PER_KWH};
use crate::pipeline::Plan;
use crate::profile::ExecOption;
use crate::Res;
use cost_estimate::{Band, Energy, EnergyBasis, EnergyRecord};

/// `Energy` from joules with a symmetric relative spread: `rel = 0.05` gives `[0.95 x, x, 1.05 x]`. `g_per_kwh`, if known,
/// adds the carbon band (kgCO2e); `None` leaves it `None`.
pub fn energy_from_joules(joules: f64, rel: f64, basis: EnergyBasis, g_per_kwh: Option<f64>) -> Res<Energy> {
    if !(rel.is_finite() && (0.0..1.0).contains(&rel)) {
        return Err(format!("relative spread must be in [0, 1), got {rel}"));
    }
    let kwh = joules / J_PER_KWH;
    let band = Band::new(kwh * (1.0 - rel), kwh, kwh * (1.0 + rel))?;
    let kg = match g_per_kwh {
        Some(g) if g.is_finite() && g >= 0.0 => Some(band.scale(g / 1000.0)?),
        Some(g) => return Err(format!("carbon intensity must be finite and >= 0, got {g}")),
        None => None,
    };
    Ok(Energy { kwh: band, kg_co2e: kg, basis })
}

/// An `EnergyRecord` is a measurement when a meter produced it and a model otherwise.
pub fn basis_of(record: &EnergyRecord) -> EnergyBasis {
    if record.is_measured() {
        EnergyBasis::Measured
    } else {
        EnergyBasis::Modelled
    }
}

/// `Energy` from a record, with no spread claimed (a point band) when measured.
pub fn energy_from_record(record: &EnergyRecord, g_per_kwh: Option<f64>) -> Res<Energy> {
    let rel = if record.is_measured() { 0.0 } else { 0.05 };
    energy_from_joules(record.total_joules, rel, basis_of(record), g_per_kwh)
}

/// A profile option from a measurement window of `repeats` identical computations at one frequency: per-computation time
/// and energy are the window's divided by `repeats`.
pub fn option_from_record(freq_mhz: u32, record: &EnergyRecord, repeats: u32) -> Res<ExecOption> {
    if repeats == 0 {
        return Err("repeats must be >= 1".into());
    }
    if !record.is_measured() {
        return Err("a profile option must come from a metered record, not a model".into());
    }
    ExecOption::new(freq_mhz, record.wall_s / repeats as f64, record.total_joules / repeats as f64)
}

/// The modelled energy of running `iterations` iterations at a frequency plan (Eq. 3 energy per iteration).
pub fn plan_energy(plan: &Plan, iterations: u64, rel: f64, g_per_kwh: Option<f64>) -> Res<Energy> {
    energy_from_joules(plan.iteration_energy_j * iterations as f64, rel, EnergyBasis::Modelled, g_per_kwh)
}

/// The same as an `EnergyRecord` with method `model` (so `is_measured()` is false).
pub fn plan_record(plan: &Plan, iterations: u64) -> Res<EnergyRecord> {
    EnergyRecord::new(
        "model",
        vec!["gpu".to_string()],
        plan.iteration_time_s * iterations as f64,
        plan.iteration_energy_j * iterations as f64,
    )
}

/// A Chase run: modelled energy and the carbon it was charged, as a band around the simulated totals.
pub fn chase_energy(run: &ChaseRun, rel: f64) -> Res<Energy> {
    let kwh = run.total_energy_j / J_PER_KWH;
    let mut e = energy_from_joules(run.total_energy_j, rel, EnergyBasis::Modelled, None)?;
    // The grams were charged period by period at the actual intensity, so the band is built from them, not from one factor.
    let kg = run.total_grams_co2 / 1000.0;
    e.kg_co2e = Some(Band::new(kg * (1.0 - rel), kg, kg * (1.0 + rel))?);
    debug_assert!((e.kwh.p50 - kwh).abs() < 1e-12);
    Ok(e)
}

/// The steady-state window of an LLM run as an `EnergyRecord` (GPU only: that is all the benchmark measures).
pub fn llm_run_record(run: &LlmRun, method: &str) -> Res<EnergyRecord> {
    EnergyRecord::new(method, vec!["gpu".to_string()], run.steady_seconds, run.steady_energy_j)
}

/// An LLM run as a sweep point for the frontier and the diagnosis. `latency_s` is the latency the application constrains
/// (median ITL for chat, whole-generation latency for code); the run's own median ITL is used when it is `None`.
pub fn config_from_llm(run: &LlmRun, report: &LlmReport, latency_s: Option<f64>) -> Res<ConfigPoint> {
    let latency = latency_s.or(run.median_itl_s).ok_or("no latency given and the run recorded no median ITL")?;
    let p = ConfigPoint {
        label: format!("{} @ {}x{} bs{}", run.model, run.gpu_model, run.num_gpus, run.max_batch),
        gpu_model: run.gpu_model.clone(),
        num_gpus: run.num_gpus,
        batch_size: run.max_batch,
        latency_s: latency,
        energy_per_work_j: report.energy_per_token_j,
        throughput: report.token_throughput,
        avg_power_w: report.avg_power_w,
        kv_cache_util: run.kv_cache_util,
        mean_running: run.mean_running,
    };
    p.validate()?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::report_llm;

    #[test]
    fn joules_become_a_kwh_band_with_carbon() {
        let e = energy_from_joules(7.2e6, 0.1, EnergyBasis::Modelled, Some(400.0)).unwrap();
        assert!((e.kwh.p50 - 2.0).abs() < 1e-12 && (e.kwh.lo - 1.8).abs() < 1e-12 && (e.kwh.hi - 2.2).abs() < 1e-12);
        let kg = e.kg_co2e.unwrap();
        assert!((kg.p50 - 0.8).abs() < 1e-12, "2 kWh x 400 g/kWh = 0.8 kg");
        assert_eq!(e.basis, EnergyBasis::Modelled);
        assert!(energy_from_joules(1.0, 0.1, EnergyBasis::Modelled, None).unwrap().kg_co2e.is_none(), "unknown stays None");
        assert!(energy_from_joules(1.0, 1.0, EnergyBasis::Modelled, None).is_err());
        assert!(energy_from_joules(1.0, 0.1, EnergyBasis::Modelled, Some(-1.0)).is_err());
        assert!(energy_from_joules(f64::NAN, 0.1, EnergyBasis::Modelled, None).is_err());
    }

    #[test]
    fn measured_records_keep_a_point_band_and_models_are_labelled() {
        let m = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 10.0, 3.6e6).unwrap();
        let e = energy_from_record(&m, None).unwrap();
        assert_eq!(e.basis, EnergyBasis::Measured);
        assert_eq!((e.kwh.lo, e.kwh.p50, e.kwh.hi), (1.0, 1.0, 1.0));
        let model = EnergyRecord::new("model", vec![], 10.0, 3.6e6).unwrap();
        assert_eq!(energy_from_record(&model, None).unwrap().basis, EnergyBasis::Modelled);
    }

    #[test]
    fn profile_options_come_from_metered_windows() {
        let m = EnergyRecord::new("nvml_total_energy", vec!["gpu".into()], 5.0, 1000.0).unwrap();
        let o = option_from_record(1410, &m, 50).unwrap();
        assert_eq!((o.freq_mhz, o.time_s, o.energy_j), (1410, 0.1, 20.0));
        assert!(option_from_record(1410, &m, 0).is_err());
        let model = EnergyRecord::new("model", vec![], 5.0, 1000.0).unwrap();
        assert!(option_from_record(1410, &model, 1).is_err());
    }

    #[test]
    fn llm_run_to_sweep_point_and_record() {
        let run = LlmRun {
            model: "qwen3-32b".into(),
            gpu_model: "B200".into(),
            num_gpus: 1,
            max_batch: 128,
            steady_energy_j: 31_200.0,
            steady_seconds: 100.0,
            steady_tokens: 100_000,
            output_tokens: vec![7035],
            median_itl_s: Some(0.03),
            kv_cache_util: Some(0.9),
            mean_running: Some(126.0),
        };
        let rep = report_llm(&run).unwrap();
        let p = config_from_llm(&run, &rep, None).unwrap();
        assert_eq!((p.batch_size, p.latency_s), (128, 0.03));
        assert!((p.energy_per_work_j - 0.312).abs() < 1e-12);
        let rec = llm_run_record(&run, "nvml_total_energy").unwrap();
        assert_eq!((rec.total_joules, rec.wall_s), (31_200.0, 100.0));
        let no_itl = LlmRun { median_itl_s: None, ..run };
        assert!(config_from_llm(&no_itl, &rep, None).is_err());
        assert!(config_from_llm(&no_itl, &rep, Some(0.05)).is_ok());
    }
}
