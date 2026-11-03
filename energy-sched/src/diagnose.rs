//! The latent-metric framework of "Where Do the Joules Go? Diagnosing Inference Energy Consumption" as a fit and a diagnosis
//! over measured configurations.
//!
//! Paper (Chung, Wu, Ma, Chowdhury, arXiv:2601.22076, read in full), Section 5 and Figure 10: time and energy are determined
//! by *latent metrics* (memory footprint, GPU utilisation, compute volume, non-GPU bottlenecks) that mediate between
//! configuration knobs (batch size, GPU count and generation, quantisation, runtime parameters) and the end metrics
//! (time, energy, throughput per watt).
//! - 5.2 Static power wastage: static power is paid for the whole execution, so a GPU that is only 60% utilised wastes 40%
//!   of the time at static power: low utilisation raises the energy of the same work.
//! - 5.3 Time-energy frontier: batch size is the primary knob; memory capacity bookends the frontier (a ceiling on batch
//!   size); application constraints (latency deadline, energy budget) pick a point on it. Footnote 4: if the GPU is
//!   underutilised a proper frontier may not exist, both time and energy fall with better utilisation.
//! - 4.1 Observation 4: raising batch size lowers energy per token (3-5x) until utilisation saturates, then plateaus.
//! - 3.2 Observation 2: CPU-side preprocessing can cap the achieved batch size and leave memory unused (KV cache
//!   utilisation falls as the bottleneck grows), the signature of a non-GPU bottleneck.
//! - 5.4: throughput per watt is the inverse of energy per unit work.
//!
//! What the paper gives is the structure and the qualitative mechanisms; it gives no functional form and no thresholds.
//! Everything quantitative below is therefore ours, written to be the simplest model that has those mechanisms, and is
//! UNVERIFIED against the paper's measurements (none are published as numbers):
//! - Utilisation-amortised energy: with static power `P_s` paid for the whole run, dynamic power proportional to utilisation
//!   `u(b) = b / (b + b_half)` (a saturating curve) and throughput `T_max u(b)`, energy per work is
//!   `e(b) = (P_s + P_d u) / (T_max u) = alpha + beta / b`, with `alpha = P_d/T_max + P_s/T_max` (the plateau: the compute
//!   volume) and `beta = P_s b_half / T_max` (the static power wasted while under-utilised). [`fit_batch_energy`] fits
//!   `alpha` and `beta` by least squares in `1/b`; `alpha / e(b)` is the utilisation proxy, `1 - alpha / e(b)` the static
//!   wastage fraction.
//! - The thresholds in [`Thresholds`] that turn the latent metrics into a verdict.

use crate::inference::ConfigPoint;
use crate::Res;

/// `e(b) = alpha + beta / b`: energy per unit work against batch size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchFit {
    /// Plateau energy per work as `b -> infinity` (the compute volume), joules.
    pub alpha: f64,
    /// Static-power wastage term, joules x batch.
    pub beta: f64,
    /// Coefficient of determination of the fit on the points given (1.0 for an exact fit; 1.0 for two points).
    pub r2: f64,
    pub n: usize,
}

impl BatchFit {
    pub fn predict(&self, batch: f64) -> f64 {
        self.alpha + self.beta / batch
    }

    /// `alpha / e(b)` in `(0, 1]`: how much of the best achievable efficiency this batch size reaches.
    pub fn utilisation(&self, batch: f64) -> f64 {
        self.alpha / self.predict(batch)
    }

    /// `1 - utilisation`: the share of the energy that is static-power wastage (Section 5.2).
    pub fn static_wastage(&self, batch: f64) -> f64 {
        1.0 - self.utilisation(batch)
    }

    /// `b_half = beta / alpha`, the batch size at which half the efficiency is reached.
    pub fn b_half(&self) -> f64 {
        self.beta / self.alpha
    }

    /// Smallest batch size within `tol` (e.g. 0.05) of the plateau energy: `e(b) <= (1 + tol) alpha`.
    pub fn batch_for_tolerance(&self, tol: f64) -> f64 {
        self.beta / (tol * self.alpha)
    }
}

/// Fits `e(b) = alpha + beta / b` to `(batch, energy per work)` points by ordinary least squares in `x = 1/b`, with
/// `alpha, beta >= 0` (energy cannot fall as batch size falls). Needs two distinct batch sizes.
pub fn fit_batch_energy(points: &[(f64, f64)]) -> Res<BatchFit> {
    if points.len() < 2 {
        return Err("fit: need at least two (batch size, energy) points".into());
    }
    if points.iter().any(|&(b, e)| !(b.is_finite() && b > 0.0 && e.is_finite() && e > 0.0)) {
        return Err("fit: batch sizes and energies must be finite and > 0".into());
    }
    let n = points.len() as f64;
    let xs: Vec<f64> = points.iter().map(|p| 1.0 / p.0).collect();
    let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return Err("fit: need at least two distinct batch sizes".into());
    }
    let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let mut beta = sxy / sxx;
    let mut alpha = my - beta * mx;
    if beta < 0.0 {
        // energy rises with batch size: no amortisation; the honest model is a constant.
        beta = 0.0;
        alpha = my;
    } else if alpha < 0.0 {
        // all energy is amortisable: constrain alpha to a tiny positive floor and refit beta through the origin in x.
        alpha = 1e-12;
        beta = (xs.iter().zip(&ys).map(|(x, y)| x * (y - alpha)).sum::<f64>() / xs.iter().map(|x| x * x).sum::<f64>()).max(0.0);
    }
    let ss_tot: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
    let ss_res: f64 = xs.iter().zip(&ys).map(|(x, y)| (y - (alpha + beta * x)).powi(2)).sum();
    let r2 = if ss_tot > 0.0 { 1.0 - ss_res / ss_tot } else { 1.0 };
    Ok(BatchFit { alpha, beta, r2, n: points.len() })
}

/// What limits the energy efficiency of a swept configuration set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limiter {
    /// KV cache / memory is nearly full at the largest batch: memory capacity bookends the frontier (Section 5.3). More GPUs
    /// (more aggregate memory) can unlock a larger batch (Section 4.5).
    MemoryCapacity,
    /// Neither memory nor the GPU is the limit: the achieved batch is below the configured one and memory sits idle, the
    /// CPU-side or other non-GPU bottleneck (Observation 2).
    NonGpuBottleneck,
    /// Energy per work is still falling: the GPU is under-utilised at the largest batch and a larger batch would help.
    GpuUtilisation,
    /// At the plateau: utilisation is saturated, remaining energy is compute volume (model, precision, hardware).
    Saturated,
    /// The application's latency target excludes the large batches that would save energy (Section 5.3, "Application
    /// constraints").
    LatencyConstraint,
}

impl Limiter {
    pub fn label(self) -> &'static str {
        match self {
            Limiter::MemoryCapacity => "memory_capacity",
            Limiter::NonGpuBottleneck => "non_gpu_bottleneck",
            Limiter::GpuUtilisation => "gpu_utilisation",
            Limiter::Saturated => "saturated",
            Limiter::LatencyConstraint => "latency_constraint",
        }
    }
}

/// Thresholds that turn latent metrics into a verdict. Ours, not the paper's (UNVERIFIED): the paper gives none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// KV cache utilisation at or above this counts as memory-bound.
    pub memory_high: f64,
    /// KV cache utilisation below this, with an under-filled batch, counts as memory being spare.
    pub memory_spare: f64,
    /// Achieved running batch below this fraction of the configured batch counts as under-filled.
    pub batch_fill: f64,
    /// Utilisation proxy at or above this counts as saturated.
    pub saturated: f64,
}

impl Default for Thresholds {
    fn default() -> Thresholds {
        Thresholds { memory_high: 0.85, memory_spare: 0.5, batch_fill: 0.8, saturated: 0.9 }
    }
}

/// The latent metrics at the largest-batch configuration, the quantities of Figure 10's blue boxes.
#[derive(Clone, Debug, PartialEq)]
pub struct Latents {
    /// The configuration they describe.
    pub label: String,
    pub batch_size: u32,
    /// Memory footprint: mean KV cache utilisation, if measured.
    pub memory_footprint: Option<f64>,
    /// GPU utilisation proxy `alpha / e(b)`.
    pub gpu_utilisation: f64,
    /// Compute volume: the plateau energy per work, joules.
    pub compute_volume_j: f64,
    /// Static-power wastage at this batch size, joules per work and as a fraction of the energy.
    pub static_wastage_j: f64,
    pub static_wastage_fraction: f64,
    /// Achieved running batch over configured batch, if measured.
    pub batch_fill: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnosis {
    pub limiter: Limiter,
    pub fit: BatchFit,
    pub latents: Latents,
    /// Energy that would be saved per work by reaching the plateau from the best feasible point: `1 - alpha / e(chosen)`.
    pub headroom_fraction: f64,
    /// Smallest batch size within 5% of the plateau, from the fit.
    pub batch_for_5pct_of_plateau: f64,
    /// Throughput per watt at the chosen (largest-batch, or best feasible) point, and the plateau's.
    pub throughput_per_watt: f64,
    pub plateau_throughput_per_watt: f64,
    pub notes: Vec<String>,
}

/// Diagnoses a sweep of one model on one hardware configuration over batch size (several points, same GPU count and GPU
/// model). `latency_target_s`, if given, restricts the "best feasible" point to those meeting it.
pub fn diagnose(points: &[ConfigPoint], latency_target_s: Option<f64>, th: &Thresholds) -> Res<Diagnosis> {
    if points.len() < 2 {
        return Err("diagnose: need a sweep of at least two configurations".into());
    }
    for p in points {
        p.validate()?;
    }
    let gpu0 = (&points[0].gpu_model, points[0].num_gpus);
    if points.iter().any(|p| (&p.gpu_model, p.num_gpus) != gpu0) {
        return Err("diagnose: a sweep must hold the GPU model and count fixed; vary batch size only".into());
    }
    let curve: Vec<(f64, f64)> = points.iter().map(|p| (p.batch_size as f64, p.energy_per_work_j)).collect();
    let fit = fit_batch_energy(&curve)?;

    let largest = points.iter().max_by_key(|p| p.batch_size).expect("non-empty");
    let feasible: Vec<&ConfigPoint> = match latency_target_s {
        Some(t) => points.iter().filter(|p| p.latency_s <= t).collect(),
        None => points.iter().collect(),
    };
    if feasible.is_empty() {
        return Err("diagnose: no configuration meets the latency target".into());
    }
    let chosen = *feasible.iter().max_by_key(|p| p.batch_size).expect("non-empty");
    let b = largest.batch_size as f64;
    let u = fit.utilisation(b);
    let fill = largest.mean_running.map(|r| r / largest.batch_size as f64);
    let mut notes = Vec::new();

    let limiter = if chosen.batch_size < largest.batch_size && fit.utilisation(chosen.batch_size as f64) < th.saturated {
        notes.push(format!(
            "the latency target excludes batch sizes above {}; the unconstrained sweep reaches utilisation {:.2}, the constrained best only {:.2}",
            chosen.batch_size,
            u,
            fit.utilisation(chosen.batch_size as f64)
        ));
        Limiter::LatencyConstraint
    } else if largest.kv_cache_util.is_some_and(|m| m >= th.memory_high) && u < th.saturated {
        notes.push("KV cache is nearly full at the largest batch while energy per work is still above the plateau: add GPUs for aggregate memory, or shrink the memory footprint".into());
        Limiter::MemoryCapacity
    } else if fill.is_some_and(|f| f < th.batch_fill) && largest.kv_cache_util.is_some_and(|m| m < th.memory_spare) && u < th.saturated {
        notes.push("the achieved batch is below the configured batch and memory is spare: a non-GPU stage (CPU preprocessing, networking) is capping the batch".into());
        Limiter::NonGpuBottleneck
    } else if u >= th.saturated {
        notes.push("energy per work has plateaued: remaining energy is compute volume (model size, precision, hardware generation)".into());
        Limiter::Saturated
    } else {
        notes.push(format!(
            "energy per work is still falling at the largest batch ({}): a larger batch would save energy if memory and latency allow",
            largest.batch_size
        ));
        Limiter::GpuUtilisation
    };

    let wastage_j = fit.beta / b;
    let plateau_tpw = 1.0 / fit.alpha;
    Ok(Diagnosis {
        limiter,
        fit,
        latents: Latents {
            label: largest.label.clone(),
            batch_size: largest.batch_size,
            memory_footprint: largest.kv_cache_util,
            gpu_utilisation: u,
            compute_volume_j: fit.alpha,
            static_wastage_j: wastage_j,
            static_wastage_fraction: fit.static_wastage(b),
            batch_fill: fill,
        },
        headroom_fraction: 1.0 - fit.alpha / chosen.energy_per_work_j,
        batch_for_5pct_of_plateau: fit.batch_for_tolerance(0.05),
        throughput_per_watt: chosen.throughput_per_watt(),
        plateau_throughput_per_watt: plateau_tpw,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(batch: u32, e: f64, lat: f64, kv: Option<f64>, running: Option<f64>) -> ConfigPoint {
        ConfigPoint {
            label: format!("bs{batch}"),
            gpu_model: "B200".into(),
            num_gpus: 1,
            batch_size: batch,
            latency_s: lat,
            energy_per_work_j: e,
            throughput: 400.0 / e,
            avg_power_w: 400.0,
            kv_cache_util: kv,
            mean_running: running,
        }
    }

    fn exact(alpha: f64, beta: f64, batches: &[u32]) -> Vec<(f64, f64)> {
        batches.iter().map(|&b| (b as f64, alpha + beta / b as f64)).collect()
    }

    #[test]
    fn fit_recovers_exact_alpha_beta() {
        let f = fit_batch_energy(&exact(0.12, 9.5, &[8, 16, 32, 64, 128, 256, 512])).unwrap();
        assert!((f.alpha - 0.12).abs() < 1e-9 && (f.beta - 9.5).abs() < 1e-9 && f.r2 > 1.0 - 1e-12);
        assert!((f.b_half() - 9.5 / 0.12).abs() < 1e-6);
    }

    // "Where Do the Joules Go?" Table 1 (page 2), Qwen 3 32B Text Conversation on 1x B200 gives two points of the sweep:
    // 0.209 J/token at batch size 128 and 0.151 J/token at the maximum batch size 512. Through two points the model is exact;
    // the check is that it reproduces both and implies a plateau below the larger-batch figure.
    #[test]
    fn table_1_two_point_fit() {
        let f = fit_batch_energy(&[(128.0, 0.209), (512.0, 0.151)]).unwrap();
        assert!((f.predict(128.0) - 0.209).abs() < 1e-12 && (f.predict(512.0) - 0.151).abs() < 1e-12);
        assert!(f.alpha > 0.0 && f.alpha < 0.151, "plateau {} below the 512-batch figure", f.alpha);
        // The paper's own statement: more batch means less energy per token (Observation 4).
        assert!(f.beta > 0.0);
        assert!(f.static_wastage(512.0) < f.static_wastage(128.0));
    }

    #[test]
    fn energy_that_rises_with_batch_fits_a_constant() {
        let f = fit_batch_energy(&[(8.0, 0.1), (64.0, 0.2)]).unwrap();
        assert_eq!(f.beta, 0.0);
        assert!((f.alpha - 0.15).abs() < 1e-12);
    }

    #[test]
    fn fit_rejects_degenerate_input() {
        assert!(fit_batch_energy(&[(8.0, 1.0)]).is_err());
        assert!(fit_batch_energy(&[(8.0, 1.0), (8.0, 2.0)]).is_err());
        assert!(fit_batch_energy(&[(0.0, 1.0), (8.0, 2.0)]).is_err());
        assert!(fit_batch_energy(&[(4.0, f64::NAN), (8.0, 2.0)]).is_err());
    }

    #[test]
    fn utilisation_and_wastage_are_complements_and_monotone_in_batch() {
        let f = BatchFit { alpha: 0.1, beta: 6.0, r2: 1.0, n: 3 };
        let mut prev = 0.0;
        for b in [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0] {
            let u = f.utilisation(b);
            assert!((u + f.static_wastage(b) - 1.0).abs() < 1e-12);
            assert!(u > prev && u <= 1.0);
            prev = u;
        }
        // the batch for 5% of plateau satisfies the definition
        let b = f.batch_for_tolerance(0.05);
        assert!((f.predict(b) - 1.05 * f.alpha).abs() < 1e-9);
    }

    fn sweep(alpha: f64, beta: f64) -> Vec<ConfigPoint> {
        [8u32, 16, 32, 64, 128, 256, 512].iter().map(|&b| p(b, alpha + beta / b as f64, 0.01 + b as f64 * 0.0002, None, None)).collect()
    }

    #[test]
    fn still_falling_is_a_utilisation_limit() {
        // b_half = 60 so even b = 512 is at u = 0.895 < 0.9... make it clearly unsaturated: beta/alpha = 400.
        let d = diagnose(&sweep(0.1, 40.0), None, &Thresholds::default()).unwrap();
        assert_eq!(d.limiter, Limiter::GpuUtilisation);
        assert!(d.headroom_fraction > 0.05);
        assert!(d.latents.static_wastage_fraction > 0.1);
        assert!(d.batch_for_5pct_of_plateau > 512.0);
    }

    #[test]
    fn a_plateau_is_saturated() {
        let d = diagnose(&sweep(0.1, 0.5), None, &Thresholds::default()).unwrap();
        assert_eq!(d.limiter, Limiter::Saturated);
        assert!(d.latents.gpu_utilisation >= 0.9);
        assert!(d.headroom_fraction < 0.1);
    }

    #[test]
    fn full_kv_cache_at_the_largest_batch_is_a_memory_limit() {
        let mut s = sweep(0.1, 40.0);
        s.last_mut().unwrap().kv_cache_util = Some(0.96);
        let d = diagnose(&s, None, &Thresholds::default()).unwrap();
        assert_eq!(d.limiter, Limiter::MemoryCapacity);
        assert!(d.notes[0].contains("GPUs"));
    }

    #[test]
    fn under_filled_batch_with_spare_memory_is_a_non_gpu_bottleneck() {
        // Observation 2: configured batch 512 but only ~150 running, KV cache 30% used.
        let mut s = sweep(0.1, 40.0);
        let last = s.last_mut().unwrap();
        last.kv_cache_util = Some(0.3);
        last.mean_running = Some(150.0);
        let d = diagnose(&s, None, &Thresholds::default()).unwrap();
        assert_eq!(d.limiter, Limiter::NonGpuBottleneck);
        assert!((d.latents.batch_fill.unwrap() - 150.0 / 512.0).abs() < 1e-12);
    }

    #[test]
    fn a_tight_latency_target_is_the_limit() {
        let s = sweep(0.1, 40.0);
        // latency at b is 0.01 + 0.0002 b: allow only b <= 64 (latency 0.0228).
        let d = diagnose(&s, Some(0.0228), &Thresholds::default()).unwrap();
        assert_eq!(d.limiter, Limiter::LatencyConstraint);
        assert!(d.notes[0].contains("64"));
        assert!(diagnose(&s, Some(0.0001), &Thresholds::default()).is_err());
    }

    #[test]
    fn throughput_per_watt_is_the_inverse_of_energy_at_the_chosen_point() {
        let d = diagnose(&sweep(0.1, 4.0), None, &Thresholds::default()).unwrap();
        let e_last = 0.1 + 4.0 / 512.0;
        assert!((d.throughput_per_watt - 1.0 / e_last).abs() / d.throughput_per_watt < 1e-9);
        assert!((d.plateau_throughput_per_watt - 10.0).abs() < 1e-9);
        assert!(d.plateau_throughput_per_watt > d.throughput_per_watt);
    }

    #[test]
    fn sweeps_must_hold_hardware_fixed_and_have_two_points() {
        let mut s = sweep(0.1, 4.0);
        s[0].num_gpus = 2;
        assert!(diagnose(&s, None, &Thresholds::default()).unwrap_err().contains("fixed"));
        assert!(diagnose(&sweep(0.1, 4.0)[..1], None, &Thresholds::default()).is_err());
    }
}
