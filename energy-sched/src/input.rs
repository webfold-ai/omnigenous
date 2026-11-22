//! The JSON the CLI reads, parsed over `cost_estimate::wire` (hashtrinity's term), strictly: unknown keys are rejected so a
//! typo is an error, not a silently ignored field. Also the sample inputs `energy-sched example <kind>` prints.

use crate::carbon::{ChaseConfig, Forecaster, PowerPoint, PowerProfile};
use crate::inference::{DiffusionRun, LlmRun};
use crate::pipeline::{ScheduleKind, StageProfile};
use crate::profile::{ExecOption, OpProfile};
use crate::Res;
use cost_estimate::wire::{only, parse_json, TermExt, T};

fn num(t: &T, key: &str, w: &str) -> Res<f64> {
    t.get(key).and_then(|v| v.as_f64()).ok_or_else(|| format!("{w}: missing or non-numeric '{key}'"))
}

fn opt_num(t: &T, key: &str, w: &str) -> Res<Option<f64>> {
    match t.get(key) {
        None | Some(T::Nb) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| format!("{w}: '{key}' must be a number or null")),
    }
}

fn uint(t: &T, key: &str, w: &str) -> Res<u64> {
    t.get(key).and_then(|v| v.as_u64()).ok_or_else(|| format!("{w}: missing or non-integer '{key}'"))
}

fn text(t: &T, key: &str, w: &str) -> Res<String> {
    t.get(key).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| format!("{w}: missing or non-string '{key}'"))
}

fn list<'a>(t: &'a T, key: &str, w: &str) -> Res<&'a [T]> {
    t.get(key).and_then(|v| v.as_arr()).ok_or_else(|| format!("{w}: missing or non-list '{key}'"))
}

fn nums(t: &T, key: &str, w: &str) -> Res<Vec<f64>> {
    list(t, key, w)?.iter().map(|v| v.as_f64().ok_or_else(|| format!("{w}: '{key}' holds a non-number"))).collect()
}

fn options(items: &[T], w: &str) -> Res<Vec<ExecOption>> {
    items
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let w = format!("{w}[{i}]");
            only(o, &["freq_mhz", "time_s", "energy_j"], &w)?;
            ExecOption::new(uint(o, "freq_mhz", &w)? as u32, num(o, "time_s", &w)?, num(o, "energy_j", &w)?)
        })
        .collect()
}

/// A Perseus frontier request.
#[derive(Debug, Clone)]
pub struct FrontierInput {
    pub schedule: ScheduleKind,
    pub micro_batches: usize,
    pub p_blocking_w: f64,
    pub straggler_s: Option<f64>,
    pub stages: Vec<StageProfile>,
}

pub fn parse_frontier(json: &str) -> Res<FrontierInput> {
    let t = parse_json(json)?;
    let w = "frontier input";
    only(&t, &["schedule", "microbatches", "unit_time_s", "p_blocking_w", "straggler_s", "noise_factor", "stages"], w)?;
    let schedule = ScheduleKind::parse(&text(&t, "schedule", w)?)?;
    let micro_batches = uint(&t, "microbatches", w)? as usize;
    let unit = num(&t, "unit_time_s", w)?;
    let pb = num(&t, "p_blocking_w", w)?;
    let noise = opt_num(&t, "noise_factor", w)?.unwrap_or(1.0);
    let straggler_s = opt_num(&t, "straggler_s", w)?;
    let mut stages = Vec::new();
    for (i, s) in list(&t, "stages", w)?.iter().enumerate() {
        let sw = format!("stages[{i}]");
        only(s, &["forward", "backward"], &sw)?;
        let f = options(list(s, "forward", &sw)?, &format!("{sw}.forward"))?;
        let b = options(list(s, "backward", &sw)?, &format!("{sw}.backward"))?;
        stages.push(StageProfile {
            forward: OpProfile::build(&format!("stage{i}.forward"), &f, unit, pb, noise)?,
            backward: OpProfile::build(&format!("stage{i}.backward"), &b, unit, pb, noise)?,
        });
    }
    if stages.is_empty() {
        return Err(format!("{w}: 'stages' is empty"));
    }
    Ok(FrontierInput { schedule, micro_batches, p_blocking_w: pb, straggler_s, stages })
}

/// A Chase simulation request.
#[derive(Debug, Clone)]
pub struct CarbonInput {
    pub cfg: ChaseConfig,
    pub profile: PowerProfile,
    pub forecaster: Forecaster,
    pub steps_per_day: usize,
    pub history: Vec<f64>,
    pub trace: Vec<f64>,
}

pub fn parse_carbon(json: &str) -> Res<CarbonInput> {
    let t = parse_json(json)?;
    let w = "carbon input";
    only(&t, &["eta", "max_power_w", "max_ci", "period_s", "total_samples", "steps_per_day", "profile", "history", "trace"], w)?;
    let cfg = ChaseConfig {
        eta: num(&t, "eta", w)?,
        max_power_w: num(&t, "max_power_w", w)?,
        max_ci: num(&t, "max_ci", w)?,
        period_s: num(&t, "period_s", w)?,
        total_samples: num(&t, "total_samples", w)?,
    };
    let steps = opt_num(&t, "steps_per_day", w)?.map_or(Ok(48usize), |x| {
        if x >= 2.0 && x.fract() == 0.0 {
            Ok(x as usize)
        } else {
            Err(format!("{w}: steps_per_day must be an integer >= 2"))
        }
    })?;
    let mut pts = Vec::new();
    for (i, p) in list(&t, "profile", w)?.iter().enumerate() {
        let pw = format!("profile[{i}]");
        only(p, &["limit_w", "throughput", "avg_power_w"], &pw)?;
        pts.push(PowerPoint {
            limit_w: num(p, "limit_w", &pw)?,
            throughput: num(p, "throughput", &pw)?,
            avg_power_w: num(p, "avg_power_w", &pw)?,
        });
    }
    let history = nums(&t, "history", w)?;
    let trace = nums(&t, "trace", w)?;
    let forecaster = Forecaster::fit(&history, steps, 0)?;
    Ok(CarbonInput { cfg, profile: PowerProfile::new(pts)?, forecaster, steps_per_day: steps, history, trace })
}

/// A set of inference runs for accounting, the Pareto recommendation and the diagnosis.
#[derive(Debug, Clone)]
pub struct InferenceInput {
    pub llm_runs: Vec<LlmRun>,
    /// Per LLM run: the latency to constrain on, if given (else the run's median ITL).
    pub llm_latency_s: Vec<Option<f64>>,
    pub diffusion_runs: Vec<DiffusionRun>,
    pub latency_target_s: Option<f64>,
}

pub fn parse_inference(json: &str) -> Res<InferenceInput> {
    let t = parse_json(json)?;
    let w = "inference input";
    only(&t, &["llm_runs", "diffusion_runs", "latency_target_s"], w)?;
    let mut llm_runs = Vec::new();
    let mut llm_latency_s = Vec::new();
    if t.get("llm_runs").is_some() {
        for (i, r) in list(&t, "llm_runs", w)?.iter().enumerate() {
            let rw = format!("llm_runs[{i}]");
            only(
                r,
                &[
                    "model",
                    "gpu_model",
                    "num_gpus",
                    "max_batch",
                    "steady_energy_j",
                    "steady_seconds",
                    "steady_tokens",
                    "output_tokens",
                    "median_itl_s",
                    "latency_s",
                    "kv_cache_util",
                    "mean_running",
                ],
                &rw,
            )?;
            let out = nums(r, "output_tokens", &rw)?;
            if out.iter().any(|x| *x < 0.0 || x.fract() != 0.0) {
                return Err(format!("{rw}: output_tokens must be non-negative integers"));
            }
            llm_runs.push(LlmRun {
                model: text(r, "model", &rw)?,
                gpu_model: text(r, "gpu_model", &rw)?,
                num_gpus: uint(r, "num_gpus", &rw)? as u32,
                max_batch: uint(r, "max_batch", &rw)? as u32,
                steady_energy_j: num(r, "steady_energy_j", &rw)?,
                steady_seconds: num(r, "steady_seconds", &rw)?,
                steady_tokens: uint(r, "steady_tokens", &rw)?,
                output_tokens: out.iter().map(|x| *x as u64).collect(),
                median_itl_s: opt_num(r, "median_itl_s", &rw)?,
                kv_cache_util: opt_num(r, "kv_cache_util", &rw)?,
                mean_running: opt_num(r, "mean_running", &rw)?,
            });
            llm_latency_s.push(opt_num(r, "latency_s", &rw)?);
        }
    }
    let mut diffusion_runs = Vec::new();
    if t.get("diffusion_runs").is_some() {
        for (i, r) in list(&t, "diffusion_runs", w)?.iter().enumerate() {
            let rw = format!("diffusion_runs[{i}]");
            only(r, &["model", "gpu_model", "num_gpus", "batch_size", "batch_energy_j", "batch_seconds"], &rw)?;
            diffusion_runs.push(DiffusionRun {
                model: text(r, "model", &rw)?,
                gpu_model: text(r, "gpu_model", &rw)?,
                num_gpus: uint(r, "num_gpus", &rw)? as u32,
                batch_size: uint(r, "batch_size", &rw)? as u32,
                batch_energy_j: num(r, "batch_energy_j", &rw)?,
                batch_seconds: num(r, "batch_seconds", &rw)?,
            });
        }
    }
    if llm_runs.is_empty() && diffusion_runs.is_empty() {
        return Err(format!("{w}: give 'llm_runs' and/or 'diffusion_runs'"));
    }
    Ok(InferenceInput { llm_runs, llm_latency_s, diffusion_runs, latency_target_s: opt_num(&t, "latency_target_s", w)? })
}

/// Sample inputs, generated (never typed in) so they stay valid.
pub mod sample {
    fn stage_json(f_scale: f64, b_scale: f64) -> String {
        let opts = |base_t: f64, base_e: f64| -> String {
            (0..8)
                .map(|k| {
                    let freq = 1400 - 100 * k;
                    let t = base_t * (1.0 + 0.09 * k as f64);
                    let e = base_e * (0.62 + 0.38 * (freq as f64 / 1400.0).powi(2) + 0.0072 * (k * k) as f64);
                    format!("{{\"freq_mhz\":{freq},\"time_s\":{t:.6},\"energy_j\":{e:.4}}}")
                })
                .collect::<Vec<_>>()
                .join(",")
        };
        format!("{{\"forward\":[{}],\"backward\":[{}]}}", opts(0.040 * f_scale, 11.0 * f_scale), opts(0.080 * b_scale, 23.0 * b_scale))
    }

    /// A 4-stage, 6-microbatch 1F1B pipeline with an imbalanced second stage (so there is intrinsic bloat) and a straggler.
    pub fn frontier() -> String {
        let stages =
            [(1.0, 1.0), (1.25, 1.25), (1.0, 1.0), (0.8, 0.8)].iter().map(|&(f, b)| stage_json(f, b)).collect::<Vec<_>>().join(",");
        format!("{{\"schedule\":\"1f1b\",\"microbatches\":6,\"unit_time_s\":0.002,\"p_blocking_w\":70,\"straggler_s\":null,\"stages\":[{stages}]}}")
    }

    fn diurnal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| {
                let a = 2.0 * std::f64::consts::PI * (t % 48) as f64 / 48.0;
                (450.0 + 250.0 * (a - 1.0).sin()).clamp(120.0, 750.0)
            })
            .collect()
    }

    fn join(v: &[f64]) -> String {
        v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",")
    }

    /// A day of history, three days of trace, an A40-like profile, Chase's constants (300 W, 750 gCO2/kWh).
    pub fn carbon() -> String {
        let s = diurnal(48 * 5);
        format!(
            "{{\"eta\":0.6,\"max_power_w\":300,\"max_ci\":750,\"period_s\":1800,\"total_samples\":{},\"steps_per_day\":48,\"profile\":[{{\"limit_w\":100,\"throughput\":52,\"avg_power_w\":95}},{{\"limit_w\":150,\"throughput\":71,\"avg_power_w\":140}},{{\"limit_w\":200,\"throughput\":84,\"avg_power_w\":185}},{{\"limit_w\":250,\"throughput\":92,\"avg_power_w\":232}},{{\"limit_w\":300,\"throughput\":96,\"avg_power_w\":280}}],\"history\":[{}],\"trace\":[{}]}}",
            96.0 * 1800.0 * 60.0,
            join(&s[..48]),
            join(&s[48..])
        )
    }

    /// A batch-size sweep of one LLM on one GPU (energy per token falls with batch size, KV cache fills), plus one diffusion run.
    pub fn inference() -> String {
        let runs: Vec<String> = [8u32, 16, 32, 64, 128, 256, 512]
            .iter()
            .map(|&b| {
                let e_tok = 0.13 + 9.9 / b as f64;
                let tokens = 200_000u64;
                let secs = 100.0;
                let kv = (0.05 + b as f64 * 0.0018).min(0.97);
                format!(
                    "{{\"model\":\"example-32b\",\"gpu_model\":\"B200\",\"num_gpus\":1,\"max_batch\":{b},\"steady_energy_j\":{:.3},\"steady_seconds\":{secs},\"steady_tokens\":{tokens},\"output_tokens\":[600,627,654],\"median_itl_s\":{:.5},\"kv_cache_util\":{kv:.3},\"mean_running\":{}}}",
                    e_tok * tokens as f64,
                    0.008 + b as f64 * 0.00012,
                    b as f64 * 0.98
                )
            })
            .collect();
        format!(
            "{{\"llm_runs\":[{}],\"diffusion_runs\":[{{\"model\":\"example-diffusion\",\"gpu_model\":\"H100\",\"num_gpus\":1,\"batch_size\":4,\"batch_energy_j\":2000,\"batch_seconds\":8}}],\"latency_target_s\":0.03}}",
            runs.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_parse() {
        let f = parse_frontier(&sample::frontier()).unwrap();
        assert_eq!((f.stages.len(), f.micro_batches), (4, 6));
        let c = parse_carbon(&sample::carbon()).unwrap();
        assert_eq!((c.history.len(), c.trace.len(), c.profile.points.len()), (48, 192, 5));
        let i = parse_inference(&sample::inference()).unwrap();
        assert_eq!((i.llm_runs.len(), i.diffusion_runs.len()), (7, 1));
    }

    #[test]
    fn unknown_keys_and_bad_values_are_errors() {
        assert!(parse_frontier(r#"{"schedule":"1f1b","typo":1}"#).unwrap_err().contains("unknown key"));
        assert!(parse_frontier("{").is_err());
        assert!(parse_carbon("{}").is_err());
        assert!(parse_inference("{}").unwrap_err().contains("llm_runs"));
        let bad = sample::inference().replace("\"output_tokens\":[600,627,654]", "\"output_tokens\":[600.5]");
        assert!(parse_inference(&bad).unwrap_err().contains("integers"));
        let no_stage = r#"{"schedule":"1f1b","microbatches":2,"unit_time_s":0.001,"p_blocking_w":1,"stages":[]}"#;
        assert!(parse_frontier(no_stage).unwrap_err().contains("empty"));
        let unk = sample::frontier().replace("\"freq_mhz\":1400", "\"freq_mhz\":1400,\"extra\":1");
        assert!(parse_frontier(&unk).unwrap_err().contains("unknown key"));
    }
}
