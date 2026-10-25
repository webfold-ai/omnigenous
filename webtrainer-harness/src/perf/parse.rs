//! Strict parsing of `training: {tokens, perf: {...}}`.
//!
//! ```yaml
//! training:
//!   tokens: 1.6e9              # whole number; total_steps is derived: ceil(tokens / (global_batch * seq))
//!   perf:
//!     model: models/megatron-126M.json     # Calculon application file or a HuggingFace llama/gpt2 config.json
//!     system: h100_sxm                      # systems/<name>.json next to the job file (or a path ending in .json)
//!     strategy: auto                        # auto: search the best strategy for hardware.count GPUs
//!     global_batch: 64                      #   auto needs the global batch (sequences per optimizer step)
//!     # strategy: explicit + strategy_file: strategies/dp8.json   (the batch then comes from the file)
//!     seq: 1024                             # optional override of the model's sequence length
//!     dtype: bfloat16                       # float8, float16, bfloat16, float32 (default bfloat16)
//!     calibration: calibration/h100.json    # optional llm-perf-model calibration; makes the estimate Calibrated
//!     dte: {arch: llemma-7b, pp: 1, mp: 1, dp: 8, micro_batch: 1, micro_batches: 4, gpu: h100-sxm, fabric: nvlink-ib}
//! ```
//! `total_steps` and `sec_per_step` cannot be given beside `perf`: they are outputs of it.

use crate::spec::{need, pos, text};
use crate::term::{only, TermExt, T};
use crate::Res;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyMode {
    /// Search for the best strategy at this global batch.
    Auto { global_batch: u64 },
    /// A Calculon execution file; its own `num_procs` and batch are used.
    Explicit { file: String },
}

/// Inputs for the ICICLE-style estimator, which cross-checks the Calculon-style one. Presets only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DteSpec {
    pub arch: String,
    pub pp: u64,
    pub mp: u64,
    pub dp: u64,
    pub micro_batch: u64,
    pub micro_batches: u64,
    pub gpu: String,
    pub fabric: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfSpec {
    pub tokens: u64,
    pub model: String,
    pub system: String,
    pub strategy: StrategyMode,
    pub seq: Option<u64>,
    pub dtype: String,
    pub calibration: Option<String>,
    pub dte: Option<DteSpec>,
    /// Directory the relative paths above are read from: the job file's. `""` means the working directory.
    pub base_dir: String,
}

/// A positive whole number from `1600000000` or `1.6e9`; never a fraction, never through a lossy cast.
fn whole(t: &T, w: &str) -> Res<u64> {
    let txt = t.as_num_text().ok_or_else(|| format!("{w}: expected a number"))?;
    if let Ok(n) = txt.parse::<u64>() {
        return if n > 0 { Ok(n) } else { Err(format!("{w}: must be > 0")) };
    }
    let f: f64 = txt.parse().map_err(|_| format!("{w}: '{txt}' is not a number"))?;
    if f.is_finite() && f > 0.0 && f.fract() == 0.0 && f < 9.0e15 {
        Ok(f as u64)
    } else {
        Err(format!("{w}: '{txt}' must be a positive whole number"))
    }
}

pub fn parse_tokens(t: &T, w: &str) -> Res<u64> {
    whole(t, w)
}

fn dte(t: &T, w: &str) -> Res<DteSpec> {
    only(t, &["arch", "pp", "mp", "dp", "micro_batch", "micro_batches", "gpu", "fabric"], w)?;
    let n = |k: &str| whole(need(t, k, w)?, &format!("{w}.{k}"));
    let s = |k: &str| text(need(t, k, w)?, &format!("{w}.{k}"));
    let d = DteSpec {
        arch: s("arch")?,
        pp: n("pp")?,
        mp: n("mp")?,
        dp: n("dp")?,
        micro_batch: n("micro_batch")?,
        micro_batches: n("micro_batches")?,
        gpu: s("gpu")?,
        fabric: s("fabric")?,
    };
    // Presets are checked here so a typo fails at load, not halfway through a plan.
    webtrainer_estimator::model::Arch::preset(&d.arch).map_err(|e| format!("{w}.arch: {e}"))?;
    webtrainer_estimator::compute::Gpu::preset(&d.gpu).map_err(|e| format!("{w}.gpu: {e}"))?;
    webtrainer_estimator::comm::Fabric::preset(&d.fabric).map_err(|e| format!("{w}.fabric: {e}"))?;
    Ok(d)
}

/// Parses the `perf` mapping; `tokens` comes from the enclosing `training` block.
pub fn parse_perf(t: &T, tokens: u64, w: &str) -> Res<PerfSpec> {
    only(t, &["model", "system", "strategy", "strategy_file", "global_batch", "seq", "dtype", "calibration", "dte"], w)?;
    let strategy = match (need(t, "strategy", w)?.as_str(), t.get("global_batch"), t.get("strategy_file")) {
        (Some("auto"), Some(g), None) => StrategyMode::Auto { global_batch: whole(g, &format!("{w}.global_batch"))? },
        (Some("auto"), None, _) => return Err(format!("{w}: strategy auto needs 'global_batch' (sequences per optimizer step)")),
        (Some("auto"), Some(_), Some(_)) => return Err(format!("{w}: strategy auto cannot take a 'strategy_file'")),
        (Some("explicit"), None, Some(f)) => StrategyMode::Explicit { file: text(f, &format!("{w}.strategy_file"))? },
        (Some("explicit"), _, None) => return Err(format!("{w}: strategy explicit needs 'strategy_file'")),
        (Some("explicit"), Some(_), Some(_)) => {
            return Err(format!("{w}: strategy explicit takes its batch from the strategy file, not from 'global_batch'"))
        }
        (other, _, _) => return Err(format!("{w}.strategy: {other:?} is not one of auto, explicit")),
    };
    let dtype = match t.get("dtype") {
        Some(d) => text(d, &format!("{w}.dtype"))?,
        None => "bfloat16".to_string(),
    };
    llm_perf_model::Dtype::parse(&dtype).map_err(|e| format!("{w}.dtype: {e}"))?;
    Ok(PerfSpec {
        tokens,
        model: text(need(t, "model", w)?, &format!("{w}.model"))?,
        system: text(need(t, "system", w)?, &format!("{w}.system"))?,
        strategy,
        seq: t.get("seq").map(|s| pos(s, &format!("{w}.seq")).map(|x| x as u64)).transpose()?,
        dtype,
        calibration: t.get("calibration").map(|c| text(c, &format!("{w}.calibration"))).transpose()?,
        dte: t.get("dte").map(|d| dte(d, &format!("{w}.dte"))).transpose()?,
        base_dir: String::new(),
    })
}
