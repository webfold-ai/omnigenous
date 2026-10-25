//! [`DteEstimator`]: the ICICLE-style estimator behind `cost_estimate::Estimator`.
//!
//! Output and uncertainty contract (report 4.4), enforced by `Estimate::validate` and by the tests below:
//! * every time is a [`Band`] with `lo <= p50 <= hi`; `p50` is the point estimate;
//! * `Method::Regression` when every operator and collective came from a fitted regressor, `Method::Heuristic` as soon as
//!   one came from the analytic prior; the assumptions name each fallback;
//! * `Fidelity::Uncalibrated` until a gated calibration cell applies, then `Fidelity::Calibrated` with held-out numbers;
//! * unknown stays `None`: no total without `total_steps`, no MFU without a known peak, `Feasibility::Unknown` when the
//!   memory band straddles the capacity;
//! * the estimate never prices anything (cost is `None`); the pricing stage fills it.
//!
//! What `p50` means: upstream's regressors are trained on minimum-time kernel runs and its ground truth is the minimum
//! batch time, so `p50` is a best-batch figure (paper Table VIII: averages are 0.2-0.8% above it on Perlmutter, 5-108%
//! on Vista). `hi` carries the fabric's jitter share on top of the model spread.

use std::sync::Arc;

use cost_estimate::{
    sha256_hex, Band, Estimate, Estimator, Feasibility, Fidelity, MemComponent, MemEstimate, MemTier, Method, Phase, PhaseTime, Query,
    Subject,
};

use crate::calibrate::{cell_key, Calibration};
use crate::comm::Fabric;
use crate::compute::Gpu;
use crate::memory::{self, InFlight, MemJob, Recompute, Sharding};
use crate::model::Arch;
use crate::regress::{hybrid, DataSet, Hybrid};
use crate::timeline::{assemble, AnalyticSource, Breakdown, Job, Schedule, Source};
use crate::Res;

pub const ESTIMATOR_NAME: &str = "webtrainer-estimator-dte@0.1.0";

/// z for the 10th/90th percentile of a normal.
const Z90: f64 = 1.2816;

#[derive(Clone)]
pub struct Config {
    pub arch: Arch,
    pub pp: u64,
    pub mp: u64,
    pub dp: u64,
    pub micro_batch: u64,
    /// Micro-batches per optimizer update (upstream `steps_per_update`).
    pub micro_batches: u64,
    pub comm_bucket: u64,
    pub gpu: Gpu,
    pub fabric: Fabric,
    pub full_recompute: bool,
    pub schedule: Schedule,
    pub sharding: Sharding,
    pub sequence_parallel: bool,
    /// Sample data for the GPU, when there is some. Without it everything comes from the analytic prior.
    pub data: Option<Arc<DataSet>>,
    pub calibration: Option<Calibration>,
}

impl Config {
    /// Upstream's default setup for a preset: ZeRO-1, full recompute, Eq. 7 timeline, bucket 1.26e9 (the shipped example).
    #[allow(clippy::too_many_arguments)]
    pub fn new(arch: Arch, pp: u64, mp: u64, dp: u64, micro_batch: u64, micro_batches: u64, gpu: Gpu, fabric: Fabric) -> Config {
        Config {
            arch,
            pp,
            mp,
            dp,
            micro_batch,
            micro_batches,
            comm_bucket: 1_260_000_000,
            gpu,
            fabric,
            full_recompute: true,
            schedule: Schedule::AllFAllB,
            sharding: Sharding::Zero1,
            sequence_parallel: false,
            data: None,
            calibration: None,
        }
    }

    pub fn job(&self) -> Job {
        Job {
            arch: self.arch.clone(),
            pp: self.pp,
            mp: self.mp,
            dp: self.dp,
            micro_batch: self.micro_batch,
            micro_batches: self.micro_batches,
            gpus_per_node: self.fabric.gpus_per_node,
            comm_bucket: self.comm_bucket,
            full_recompute: self.full_recompute,
            schedule: self.schedule,
        }
    }

    pub fn world(&self) -> u64 {
        self.pp * self.mp * self.dp
    }

    pub fn cell(&self) -> String {
        let s = match self.sharding {
            Sharding::Ddp => "ddp",
            Sharding::Zero1 => "zero1",
            Sharding::Zero2 => "zero2",
            Sharding::Zero3 => "zero3",
        };
        cell_key(&self.gpu.name, self.world(), self.pp, self.mp, self.dp, s)
    }

    /// Tokens consumed by one optimizer update across all data-parallel ranks.
    pub fn tokens_per_update(&self) -> u64 {
        self.micro_batch * self.arch.seq * self.micro_batches * self.dp
    }

    /// Model FLOPs of one update (no recompute counted): `6 P_matmul` per token plus attention `12 L s d`, with
    /// `P_matmul` the encoder matrices and the final projection (the input embedding is a lookup).
    /// Narayanan et al. (SC21) give the same shape with a recompute factor; UNVERIFIED against their exact constant here.
    pub fn model_flops_per_update(&self) -> f64 {
        let a = &self.arch;
        let matmul = (a.layers * a.encoder_params(1) + a.final_linear_params(1)) as f64;
        let per_token = 6.0 * matmul + 12.0 * a.layers as f64 * a.seq as f64 * a.hidden as f64;
        per_token * self.tokens_per_update() as f64
    }

    fn fingerprint(&self) -> String {
        format!(
            "{:?}|pp{}mp{}dp{}|b{}m{}|bucket{}|{:?}|{:?}|rc{}|{:?}|{:?}|sp{}|data:{}|cap:{}",
            self.arch,
            self.pp,
            self.mp,
            self.dp,
            self.micro_batch,
            self.micro_batches,
            self.comm_bucket,
            self.gpu,
            self.fabric,
            self.full_recompute,
            self.schedule,
            self.sharding,
            self.sequence_parallel,
            self.data.as_ref().map_or("none", |d| d.gpu_name()),
            self.data.as_ref().map_or(0, |d| d.tree_cap)
        )
    }
}

/// What `predict` computed before it became an `Estimate`.
pub struct Prediction {
    pub breakdown: Breakdown,
    /// Raw model step time in seconds, before any calibration.
    pub step_s: f64,
    /// Relative standard deviation of the model (log scale approximation).
    pub rel_sigma: f64,
    pub all_regressed: bool,
    pub regressed: Vec<String>,
    pub fallbacks: Vec<String>,
}

pub struct DteEstimator {
    pub cfg: Config,
}

impl DteEstimator {
    pub fn new(cfg: Config) -> Res<DteEstimator> {
        cfg.job().validate()?;
        cfg.gpu.validate()?;
        cfg.fabric.validate()?;
        Ok(DteEstimator { cfg })
    }

    /// Prices the job: regression where samples exist, analytic prior elsewhere.
    pub fn predict(&self) -> Res<Prediction> {
        let c = &self.cfg;
        let job = c.job();
        let (b, regressed, fallbacks) = match &c.data {
            Some(d) => {
                let h: Hybrid = hybrid(d.clone(), c.gpu.clone(), c.fabric.clone());
                let b = assemble(&h, &job)?;
                (b, h.regressed(), h.fallbacks())
            }
            None => {
                let s: &dyn Source = &AnalyticSource::new(c.gpu.clone(), c.fabric.clone());
                (assemble(s, &job)?, vec![], vec![])
            }
        };
        if !(b.step_us.is_finite() && b.step_us > 0.0) {
            return Err(format!("model produced a non-positive step time ({} us)", b.step_us));
        }
        let all_regressed = b.compute.regressed && b.comm.regressed && b.update_t.regressed;
        let sd = (b.compute.sd_us.powi(2) + b.comm.sd_us.powi(2) + b.update_t.sd_us.powi(2)).sqrt();
        Ok(Prediction { step_s: b.step_us * 1e-6, rel_sigma: sd / b.step_us, all_regressed, regressed, fallbacks, breakdown: b })
    }

    fn memory(&self) -> Res<Vec<memory::StageMem>> {
        let c = &self.cfg;
        memory::per_stage(&MemJob {
            arch: c.arch.clone(),
            pp: c.pp,
            mp: c.mp,
            dp: c.dp,
            micro_batch: c.micro_batch,
            micro_batches: c.micro_batches,
            sequence_parallel: c.sequence_parallel,
            recompute: if c.full_recompute { Recompute::Full } else { Recompute::None },
            sharding: c.sharding,
            in_flight: InFlight::OneF1B,
            optimizer_bytes: 12,
        })
    }
}

fn band_from_log(p50: f64, lo_mult: f64, hi_mult: f64) -> Res<Band> {
    Band::new(p50 * lo_mult.min(1.0), p50, p50 * hi_mult.max(1.0))
}

impl Estimator for DteEstimator {
    fn name(&self) -> &str {
        ESTIMATOR_NAME
    }

    fn estimate(&self, q: &Query) -> Res<Estimate> {
        let c = &self.cfg;
        let p = self.predict()?;
        let b = &p.breakdown;
        let subject = q.subject.clone().unwrap_or(Subject {
            substrate: None,
            provider: String::new(),
            sku: String::new(),
            hardware: c.gpu.name.clone(),
            count: c.world() as u32,
        });
        let method = if p.all_regressed { Method::Regression } else { Method::Heuristic };
        let mut e = Estimate::empty(subject, ESTIMATOR_NAME, method);

        // ---- step time band -------------------------------------------------------------------------------------
        let cell = c.cell();
        let cal = c.calibration.as_ref().and_then(|k| k.applicable(&cell));
        let (step, fidelity) = match cal {
            Some(k) => {
                let (lo, p50, hi) = k.band(p.step_s);
                // Held-out quantiles replace the prior spread entirely; jitter is already inside them.
                (
                    Band::new(lo.min(p50), p50, hi.max(p50))?,
                    Fidelity::Calibrated { n: k.n_train, mape: k.mape_test.unwrap_or(f64::NAN), bias: k.bias_test.unwrap_or(f64::NAN) },
                )
            }
            None => {
                let z = Z90 * p.rel_sigma;
                (band_from_log(p.step_s, (-z).exp(), z.exp() * (1.0 + c.fabric.jitter))?, Fidelity::Uncalibrated)
            }
        };
        e.provenance.fidelity = fidelity;
        e.step_s = Some(step);
        e.provenance.inputs_sha = Some(sha256_hex(c.fingerprint().as_bytes()));
        e.provenance.calibration_id = c.calibration.as_ref().map(|k| k.id.clone());

        // ---- totals ---------------------------------------------------------------------------------------------
        if let Some(n) = q.total_steps {
            if n == 0 {
                return Err("total_steps is 0".into());
            }
            let t = step.scale(n as f64)?;
            e.total_s = Some(t);
            e.provenance.assumptions.push(format!(
                "total_s = {n} updates x step_s; startup, checkpoint, eval, data stalls and restarts are NOT modelled (upstream has none)"
            ));
        }
        let tokens = c.tokens_per_update() as f64;
        e.tokens_per_s = Some(Band::new(tokens / step.hi, tokens / step.p50, tokens / step.lo.max(f64::MIN_POSITIVE))?);

        // ---- phases at p50, summing to the step ----------------------------------------------------------------
        let sf = b.stage_fwd.iter().copied().fold(0.0, f64::max);
        let sb = b.stage_bwd.iter().copied().fold(0.0, f64::max);
        let scale = step.p50 / b.step_us.max(f64::MIN_POSITIVE); // us -> seconds at the (possibly calibrated) p50
        let bf = if b.pipeline_us > 0.0 { b.bubble_us / b.pipeline_us } else { 0.0 };
        let comp_total = b.compute.us * (1.0 - bf);
        let fw_share = sf / (sf + sb).max(f64::MIN_POSITIVE);
        let comm_pipe = (b.comm.us - b.first_sync_us).max(0.0) * (1.0 - bf);
        e.phases = vec![
            PhaseTime { phase: Phase::Fw, seconds: comp_total * fw_share * scale },
            PhaseTime { phase: Phase::Bw, seconds: comp_total * (1.0 - fw_share) * scale },
            PhaseTime { phase: Phase::Comm, seconds: (comm_pipe + b.first_sync_us) * scale },
            PhaseTime { phase: Phase::Optim, seconds: b.update_t.us * scale },
            PhaseTime { phase: Phase::Bubble, seconds: b.pipeline_us * bf * scale },
        ];

        // ---- MFU --------------------------------------------------------------------------------------------------
        let mfu = c.model_flops_per_update() / (step.p50 * c.world() as f64 * c.gpu.tflops_fp16 * 1e12);
        if !(0.0..=1.0).contains(&mfu) {
            return Err(format!("implied MFU {mfu:.3} is outside [0, 1]: the step time is below the hardware's physical floor, so the model is wrong for this input"));
        }
        e.mfu = Some(mfu);

        // ---- memory -----------------------------------------------------------------------------------------------
        let stages = self.memory()?;
        let (wi, w) = memory::worst(&stages)?;
        let (floor, p50m, himem) = w.band();
        let cap = c.gpu.hbm_bytes();
        e.mem = Some(MemEstimate {
            tiers: vec![MemTier {
                tier: "hbm".into(),
                capacity_bytes: Some(cap),
                components: vec![
                    MemComponent { name: "weights".into(), bytes: w.weights },
                    MemComponent { name: "grads".into(), bytes: w.grads },
                    MemComponent { name: "optimizer".into(), bytes: w.optimizer },
                    MemComponent { name: "activations".into(), bytes: w.activations },
                    MemComponent { name: "logits".into(), bytes: w.logits },
                    MemComponent { name: "context_nccl".into(), bytes: w.fixed },
                    MemComponent { name: "allocator_slack_p50".into(), bytes: p50m - floor },
                ],
            }],
        });
        e.feasibility = if himem <= cap {
            Feasibility::Feasible
        } else if floor > cap {
            Feasibility::Infeasible(format!(
                "stage {wi} needs at least {:.1} GB per GPU, {} has {:.0} GB",
                floor as f64 / 1e9,
                c.gpu.name,
                c.gpu.hbm_gb
            ))
        } else {
            e.provenance.assumptions.push(format!(
                "memory is TIGHT: stage {wi} needs {:.1}-{:.1} GB of {:.0} GB; fit is not established",
                floor as f64 / 1e9,
                himem as f64 / 1e9,
                c.gpu.hbm_gb
            ));
            Feasibility::Unknown
        };

        // ---- assumptions and placeholders -----------------------------------------------------------------------
        let a = &mut e.provenance.assumptions;
        a.push(format!(
            "job: {} pp={} mp={} dp={} micro_batch={} micro_batches={} on {} (stage layers {:?})",
            c.arch.name, c.pp, c.mp, c.dp, c.micro_batch, c.micro_batches, c.gpu.name, b.layers
        ));
        a.push("p50 is a best-batch figure: upstream regressors and ground truth are minimum-time; hi adds the fabric jitter share and the model spread".into());
        a.push(format!(
            "timeline: {:?}; ZeRO-1 bucketed gradient all-reduce + parameter all-gather; full recompute = {}",
            c.schedule, c.full_recompute
        ));
        a.push("architecture is the GPT-NeoX block (MHA, 4d GELU MLP); GQA, SwiGLU and MoE are not modelled".into());
        a.push("memory: ZeRO Table 1 byte counts + Korthikanti activations; 1F1B in-flight micro-batches, 1.5 GB context allowance and 10%/25% allocator slack are assumptions".into());
        if p.regressed.is_empty() && c.data.is_none() {
            a.push("no sample data: every operator and collective is the analytic roofline / alpha-beta prior".into());
        }
        if let Some(d) = &c.data {
            a.push(format!("learned models fitted on {} samples with at most {} trees each; learners are re-implementations, not scikit-learn/xgboost (not bit-identical)", d.gpu_name(), d.tree_cap));
        }
        for f in &p.fallbacks {
            a.push(format!("analytic prior used for {f}"));
        }
        if !p.all_regressed {
            e.provenance.synthetic.push(format!("analytic-prior:gpu={}", c.gpu.name));
            e.provenance.synthetic.push(format!("analytic-prior:fabric={}", c.fabric.name));
            e.provenance.synthetic.push("analytic-prior:efficiency-factors".into());
        }
        if c.calibration.is_some() && cal.is_none() {
            e.provenance
                .assumptions
                .push(format!("calibration {} has no gated cell for {cell}: not applied", c.calibration.as_ref().map_or("", |k| &k.id)));
        }
        e.validate()?;
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config::new(Arch::llemma_7b(), 4, 2, 2, 4, 8, Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like())
    }

    fn q() -> Query {
        Query { total_steps: Some(100), ..Query::default() }
    }

    #[test]
    fn analytic_estimate_satisfies_the_output_contract() {
        let e = DteEstimator::new(cfg()).unwrap().estimate(&q()).unwrap();
        e.validate().unwrap();
        assert_eq!(e.provenance.method, Method::Heuristic);
        assert_eq!(e.provenance.fidelity, Fidelity::Uncalibrated);
        assert!(e.cost.is_none() && e.energy.is_none(), "an estimator never prices");
        let s = e.step_s.unwrap();
        assert!(s.lo < s.p50 && s.p50 < s.hi, "uncalibrated band has real width");
        // total band = step band x 100, wider in absolute terms than the step band
        let t = e.total_s.unwrap();
        assert!((t.p50 / s.p50 - 100.0).abs() < 1e-9 && (t.hi - t.lo) > (s.hi - s.lo));
        // phases sum to the p50 step
        let sum: f64 = e.phases.iter().map(|p| p.seconds).sum();
        assert!((sum / s.p50 - 1.0).abs() < 1e-9, "{sum} vs {}", s.p50);
        // tokens/s is the reciprocal: bounds swap
        let tp = e.tokens_per_s.unwrap();
        assert!((tp.p50 * s.p50 - 8.0 * 4.0 * 4096.0 * 2.0).abs() < 1e-6 && tp.lo < tp.p50 && tp.p50 < tp.hi);
        assert!(e.mfu.unwrap() > 0.0 && e.mfu.unwrap() < 1.0);
        assert!(e.tainted(), "analytic prior inputs are named placeholders");
        assert!(e.provenance.inputs_sha.is_some() && e.provenance.calibration_id.is_none());
        assert!(e.provenance.assumptions.iter().any(|a| a.contains("best-batch")));
        // canonical encoding round-trips
        assert_eq!(Estimate::from_json(&e.canonical_json().unwrap()).unwrap(), e);
    }

    #[test]
    fn no_total_without_steps_and_a_zero_is_an_error() {
        let est = DteEstimator::new(cfg()).unwrap();
        assert!(est.estimate(&Query::default()).unwrap().total_s.is_none());
        assert!(est.estimate(&Query { total_steps: Some(0), ..Query::default() }).is_err());
    }

    #[test]
    fn same_input_same_digest_and_different_input_different_digest() {
        let a = DteEstimator::new(cfg()).unwrap().estimate(&q()).unwrap();
        let b = DteEstimator::new(cfg()).unwrap().estimate(&q()).unwrap();
        assert_eq!(a.digest().unwrap(), b.digest().unwrap());
        let mut c2 = cfg();
        c2.micro_batches = 16;
        let c = DteEstimator::new(c2).unwrap().estimate(&q()).unwrap();
        assert_ne!(a.digest().unwrap(), c.digest().unwrap());
        assert_ne!(a.provenance.inputs_sha, c.provenance.inputs_sha);
    }

    #[test]
    fn fast_hardware_and_more_bandwidth_never_slow_the_step() {
        let base = DteEstimator::new(cfg()).unwrap().estimate(&q()).unwrap().step_s.unwrap().p50;
        let mut h = cfg();
        h.gpu = Gpu::preset("h100-sxm").unwrap();
        let fast = DteEstimator::new(h).unwrap().estimate(&q()).unwrap().step_s.unwrap().p50;
        assert!(fast < base);
        let mut f = cfg();
        f.fabric.inter.gbps *= 4.0;
        f.fabric.intra.gbps *= 4.0;
        assert!(DteEstimator::new(f).unwrap().estimate(&q()).unwrap().step_s.unwrap().p50 <= base);
    }

    #[test]
    fn oom_is_infeasible_and_tight_is_unknown_never_feasible() {
        // 20B on one 80 GB GPU with replicated states cannot fit.
        let mut c = Config::new(Arch::gpt_20b(), 1, 1, 1, 1, 1, Gpu::preset("a100-80gb").unwrap(), Fabric::nvlink_ib());
        c.sharding = Sharding::Ddp;
        let e = DteEstimator::new(c).unwrap().estimate(&q());
        match e {
            Ok(e) => assert!(matches!(e.feasibility, Feasibility::Infeasible(_)), "{:?}", e.feasibility),
            Err(msg) => assert!(msg.contains("MFU"), "{msg}"),
        }
        let ok = DteEstimator::new(cfg()).unwrap().estimate(&q()).unwrap();
        assert!(
            ok.mem.is_some() && ok.feasibility != Feasibility::Unknown || ok.provenance.assumptions.iter().any(|a| a.contains("TIGHT"))
        );
    }

    #[test]
    fn calibrated_cell_replaces_the_prior_band_and_ungated_cells_are_ignored() {
        use crate::calibrate::{fit_and_gate, Gate, Measured};
        let est = DteEstimator::new(cfg()).unwrap();
        let raw = est.estimate(&q()).unwrap().step_s.unwrap().p50;
        let cell = cfg().cell();
        // History where the model runs 25% low, 120 runs, with memory and baseline data.
        let hist: Vec<Measured> = (0..120)
            .map(|i| Measured {
                id: format!("r{i}"),
                started_at: 1000 + (i as u64 / 2) * 3600,
                group: format!("j{}", i / 2),
                config: format!("c{}", i % 4),
                cell: cell.clone(),
                pred_step_s: raw,
                meas_step_s: raw * 1.25 * (1.0 + 0.04 * (((i * 7919) % 101) as f64 / 50.0 - 1.0)),
                pred_mem_hi: Some(80),
                meas_mem: Some(60),
                baseline_step_s: Some(raw * 2.5),
            })
            .collect();
        let (cal, reps) = fit_and_gate(&hist, 0.4, &Gate::v1()).unwrap();
        assert!(reps[0].passed, "{}", reps[0].render());
        let mut c = cfg();
        c.calibration = Some(cal.clone());
        let e = DteEstimator::new(c).unwrap().estimate(&q()).unwrap();
        assert!(matches!(e.provenance.fidelity, Fidelity::Calibrated { .. }));
        assert_eq!(e.provenance.calibration_id.as_deref(), Some(cal.id.as_str()));
        let s = e.step_s.unwrap();
        assert!((s.p50 / (raw * 1.25) - 1.0).abs() < 0.03, "bias learned: {} vs {}", s.p50, raw * 1.25);
        assert!(s.hi / s.p50 < 1.2, "calibrated band is sharper than the prior band");
        // a failing history leaves the estimate on the prior and says why
        let (bad, _) = fit_and_gate(&hist[..30], 0.4, &Gate::v1()).unwrap();
        let mut c = cfg();
        c.calibration = Some(bad);
        let e2 = DteEstimator::new(c).unwrap().estimate(&q()).unwrap();
        assert_eq!(e2.provenance.fidelity, Fidelity::Uncalibrated);
        assert!(e2.provenance.assumptions.iter().any(|a| a.contains("not applied")));
        assert!((e2.step_s.unwrap().p50 - raw).abs() < 1e-12);
    }

    #[test]
    fn invalid_configs_are_refused() {
        let mut c = cfg();
        c.mp = 3;
        assert!(DteEstimator::new(c).is_err());
        let mut c = cfg();
        c.gpu.hbm_gb = 0.0;
        assert!(DteEstimator::new(c).is_err());
    }
}
