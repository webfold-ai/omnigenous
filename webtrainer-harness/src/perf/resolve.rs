//! Plan-time resolution of a [`PerfSpec`]: model and system files in, a priced-ready time `Estimate` out.
//!
//! Order (docs/research/calculon.md 4.6 and 4.8):
//! 1. `total_steps = ceil(tokens / (global_batch * seq))`, `global_batch` from the spec (auto) or the strategy file.
//! 2. `llm_perf_model::PerfEstimator` answers with a step-time band (uncalibrated: `lo = p50`, `hi = 2 p50`, a stated
//!    assumption of that crate; calibrated: the calibration's MAPE and bias).
//! 3. With a `dte` sub-block, `webtrainer_estimator::DteEstimator` answers over the same job, and
//!    `webtrainer_estimator::reconcile::reconcile` merges the two: `max/min > 1.5` on `step_s.p50` warns and takes the
//!    larger `hi`; a lower-MAPE calibrated estimator leads. Disagreement is never smoothed away.
//! 4. `sec_per_step` is the reconciled `step_s.p50`. The returned estimate keeps the band, so the substrate model's cost
//!    band carries `hi` and the guard can bound a run by it.
//!
//! Neither estimator sees money. Pricing is `compute_catalog::price`, applied to the estimate this returns.

use super::parse::{PerfSpec, StrategyMode};
use crate::spec::{Hardware, Training};
use crate::Res;
use cost_estimate::{Estimate, Estimator, Query, Subject};
use llm_perf_model::estimator::{PerfEstimator, StrategyChoice};
use llm_perf_model::model::ModelSpec;
use llm_perf_model::plan::calibrate::Calibration;
use llm_perf_model::search::SearchSpace;
use llm_perf_model::strategy::Strategy;
use llm_perf_model::system::{Dtype, SystemSpec};
use std::path::{Path, PathBuf};
use webtrainer_estimator::comm::Fabric;
use webtrainer_estimator::compute::Gpu;
use webtrainer_estimator::estimator::{Config, DteEstimator};
use webtrainer_estimator::model::Arch;
use webtrainer_estimator::reconcile::reconcile;

/// What a `perf` block turned into.
#[derive(Clone, Debug)]
pub struct PerfPlan {
    /// The harness's own training pair, derived: what the hand-typed block would have said.
    pub training: Training,
    /// The reconciled time estimate (step band, total band, provenance, assumptions) to be priced.
    pub estimate: Estimate,
    /// `max/min` of the estimators' `step_s.p50`, when two ran.
    pub ratio: Option<f64>,
    /// Set when the estimators disagree by more than 1.5x.
    pub warning: Option<String>,
}

fn at(base: &str, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() || base.is_empty() {
        p.to_path_buf()
    } else {
        Path::new(base).join(p)
    }
}

fn read(path: &Path) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn stem(path: &str) -> String {
    Path::new(path).file_stem().map_or_else(|| path.to_string(), |s| s.to_string_lossy().into_owned())
}

fn load_model(spec: &PerfSpec) -> Res<ModelSpec> {
    let path = at(&spec.base_dir, &spec.model);
    let text = read(&path)?;
    let seq = spec.seq.unwrap_or(0);
    let mut m = if text.contains("\"model_type\"") {
        ModelSpec::from_hf_config(&text, &stem(&spec.model), seq)
    } else {
        ModelSpec::from_calculon_json(&text, &stem(&spec.model))
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    if seq > 0 {
        m.seq = seq;
    }
    Ok(m)
}

/// `system: h100_sxm` is `systems/h100_sxm.json` beside the job file; a value ending in `.json` is a path.
pub fn system_path(spec: &PerfSpec) -> PathBuf {
    if spec.system.ends_with(".json") {
        at(&spec.base_dir, &spec.system)
    } else {
        at(&spec.base_dir, &format!("systems/{}.json", spec.system))
    }
}

fn load_system(spec: &PerfSpec) -> Res<SystemSpec> {
    let path = system_path(spec);
    SystemSpec::from_json(&read(&path)?, &spec.system).map_err(|e| format!("{}: {e}", path.display()))
}

/// Runs the estimators for one arm's hardware. `subject` is the arm's, so the estimate names the provider and SKU.
pub fn resolve(spec: &PerfSpec, hw: &Hardware, subject: Subject) -> Res<PerfPlan> {
    let count = u64::from(hw.count);
    let model = load_model(spec)?;
    let system = load_system(spec)?;
    let dtype = Dtype::parse(&spec.dtype)?;
    let (choice, global_batch, how) = match &spec.strategy {
        StrategyMode::Auto { global_batch } => {
            let mut space = SearchSpace::new(count, *global_batch, dtype);
            space.fixed_batch = Some(*global_batch);
            (StrategyChoice::Search(Box::new(space)), *global_batch, format!("auto-searched over {count} GPU(s)"))
        }
        StrategyMode::Explicit { file } => {
            let path = at(&spec.base_dir, file);
            let st = Strategy::from_json(&read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
            if st.num_procs != count {
                return Err(format!(
                    "{}: the strategy uses {} processes but the arm's hardware.count is {count}",
                    path.display(),
                    st.num_procs
                ));
            }
            let gb = st.global_batch;
            (StrategyChoice::Fixed(Box::new(st)), gb, "explicit strategy file".to_string())
        }
    };
    let tokens_per_step = global_batch.checked_mul(model.seq).filter(|t| *t > 0).ok_or("global_batch x seq is zero or overflows")?;
    let total_steps = spec.tokens.div_ceil(tokens_per_step);
    let calibration = spec
        .calibration
        .as_ref()
        .map(|c| {
            let p = at(&spec.base_dir, c);
            Calibration::from_json(&read(&p)?).map_err(|e| format!("{}: {e}", p.display()))
        })
        .transpose()?;
    let q = Query { subject: Some(subject), total_steps: Some(total_steps), ..Query::default() };
    let perf = PerfEstimator { model: model.clone(), system, choice, calibration }.estimate(&q)?;
    if let cost_estimate::Feasibility::Infeasible(why) = &perf.feasibility {
        return Err(format!("llm-perf-model: no feasible strategy: {why}"));
    }
    let (mut estimate, ratio, warning, cross) = match &spec.dte {
        None => (perf, None, None, "no dte block: a single estimator, nothing cross-checked".to_string()),
        Some(d) => {
            let cfg = Config::new(
                Arch::preset(&d.arch)?,
                d.pp,
                d.mp,
                d.dp,
                d.micro_batch,
                d.micro_batches,
                Gpu::preset(&d.gpu)?,
                Fabric::preset(&d.fabric)?,
            );
            if cfg.world() != count {
                return Err(format!("dte: pp x mp x dp = {} but the arm's hardware.count is {count}", cfg.world()));
            }
            if cfg.tokens_per_update() != tokens_per_step {
                return Err(format!(
                    "dte: one update consumes {} tokens but the perf block's step is {tokens_per_step} (global_batch x seq); \
                     the two estimators must price the same step",
                    cfg.tokens_per_update()
                ));
            }
            let dte = DteEstimator::new(cfg)?.estimate(&q)?;
            let r = reconcile(&perf, &dte)?;
            let cross = format!(
                "cross-checked against {} (primary: {}; step_s.p50 max/min {}, limit {})",
                dte.provenance.estimator,
                r.primary,
                r.ratio.map_or("n/a".to_string(), |x| format!("{x:.3}x")),
                webtrainer_estimator::reconcile::DISAGREEMENT_RATIO
            );
            (r.estimate, r.ratio, r.warning, cross)
        }
    };
    let step = estimate.step_s.ok_or("the estimator gave no step time")?;
    estimate.provenance.assumptions.push(format!(
        "perf block: {} tokens / (global_batch {global_batch} x seq {}) = {total_steps} steps (rounded up); sec_per_step = step_s.p50 = {:.6}; strategy {how}; {cross}",
        spec.tokens, model.seq, step.p50
    ));
    estimate.provenance.assumptions.push(format!(
        "perf files: model {}, system {} (not cross-checked against the arm's gpu '{}')",
        spec.model,
        spec.system,
        hw.gpu.as_deref().unwrap_or("none")
    ));
    estimate.validate()?;
    Ok(PerfPlan { training: Training { total_steps, sec_per_step: step.p50 }, estimate, ratio, warning })
}
