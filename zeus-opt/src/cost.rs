//! The energy-time cost metric (paper section 3.2, Equations 1 to 7).
//!
//! Rust port, modified, of `zeus/utils/metric.py::zeus_cost` (Apache-2.0, ml-energy/zeus).
//!
//! ```text
//! C(b, p; eta) = eta * ETA(b, p) + (1 - eta) * MAXPOWER * TTA(b, p)          (Equation 2)
//!              = (eta * AvgPower(b, p) + (1 - eta) * MAXPOWER) * TTA(b, p)   (Equation 3)
//! ```
//!
//! `eta` in `[0, 1]`: 0 optimises time only, 1 energy only. `MAXPOWER` is the maximum power limit the GPU supports, a
//! constant that puts time on the same unit (joules) as energy. For `n` GPUs the repo uses `n * MAXPOWER` and the sum of
//! the GPUs' energy (`ZeusCost.select`), which this module does through `world_size`.

pub type Res<T> = Result<T, String>;

/// Paper default (section 6.1: "By default, we highlight eta = 0.5").
pub const DEFAULT_ETA: f64 = 0.5;

pub fn check_eta(eta: f64) -> Res<()> {
    if eta.is_finite() && (0.0..=1.0).contains(&eta) {
        Ok(())
    } else {
        Err(format!("eta_knob {eta} must be in [0, 1]"))
    }
}

/// `eta * energy + (1 - eta) * max_power * time`. Units: joules, seconds, watts. Like the Python function this does not
/// validate `eta` (the caller does, once: [`check_eta`]).
pub fn zeus_cost(energy_j: f64, time_s: f64, eta: f64, max_power_w: f64) -> f64 {
    eta * energy_j + (1.0 - eta) * max_power_w * time_s
}

/// Equation 7's argument: the cost of one epoch at average power `avg_power_w` and `epochs_per_s` throughput.
pub fn epoch_cost(avg_power_w: f64, epochs_per_s: f64, eta: f64, max_power_w: f64) -> Res<f64> {
    check_eta(eta)?;
    if !(epochs_per_s.is_finite() && epochs_per_s > 0.0) {
        return Err(format!("throughput {epochs_per_s} must be finite and > 0"));
    }
    Ok((eta * avg_power_w + (1.0 - eta) * max_power_w) / epochs_per_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eta_extremes_are_pure_energy_and_pure_time() {
        assert_eq!(zeus_cost(1000.0, 10.0, 1.0, 250.0), 1000.0);
        assert_eq!(zeus_cost(1000.0, 10.0, 0.0, 250.0), 2500.0);
        assert_eq!(zeus_cost(1000.0, 10.0, 0.5, 250.0), 1750.0);
    }

    // The zeus test_explorer.py helper builds a result with energy = 1 and time = (2c - 1) / max_power so that
    // zeus_cost(energy, time, 0.5, max_power) == c, and asserts isclose. Same construction, same check.
    #[test]
    fn zeus_repo_test_construction_round_trips() {
        let max_power = 3000.0;
        for c in [7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 22.0] {
            let time = (2.0 * c - 1.0) / max_power;
            assert!((zeus_cost(1.0, time, 0.5, max_power) - c).abs() < 1e-12);
        }
    }

    // Equation 5 / 7: cost of a job = Epochs(b) * EpochCost, when ETA = AvgPower * TTA and TTA = Epochs / Throughput.
    #[test]
    fn equation_5_epochs_times_epoch_cost_equals_job_cost() {
        let (avg_p, epochs, thr, eta, maxp) = (180.0, 12.0, 0.02, 0.3, 250.0);
        let tta = epochs / thr;
        let eta_j = avg_p * tta;
        let job = zeus_cost(eta_j, tta, eta, maxp);
        let via_epochs = epochs * epoch_cost(avg_p, thr, eta, maxp).unwrap();
        assert!((job - via_epochs).abs() < 1e-9 * job);
    }

    #[test]
    fn validation() {
        assert!(check_eta(0.0).is_ok() && check_eta(1.0).is_ok());
        for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(check_eta(bad).is_err());
        }
        assert!(epoch_cost(100.0, 0.0, 0.5, 250.0).is_err());
        assert!(epoch_cost(100.0, 1.0, 2.0, 250.0).is_err());
    }
}
