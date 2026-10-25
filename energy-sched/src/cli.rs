//! The command line as a library function: `run(args)` returns the text to print, so every subcommand is testable without
//! spawning a process. No clap: the grammar is `<command> [file] [--flag value]...`.

use crate::bridge;
use crate::carbon::{compare, run_chase, run_normal};
use crate::diagnose::{diagnose, Thresholds};
use crate::inference::{pareto_frontier, recommend, report_diffusion, report_llm, ConfigPoint};
use crate::input::{parse_carbon, parse_frontier, parse_inference, sample};
use crate::pd::PdConfig;
use crate::pipeline::{PipelineFrontier, Plan};
use crate::Res;
use cost_estimate::wire::{arr, canonical, f, i, obj, s, TermExt, T};
use cost_estimate::Energy;

pub const USAGE: &str = "energy-sched: Perseus frontier, Chase carbon control, ML.ENERGY inference accounting and diagnosis

usage:
  energy-sched example <frontier|carbon|inference>        print a sample input
  energy-sched frontier <file.json> [--straggler SECONDS] [--json]
  energy-sched carbon <file.json> [--json]
  energy-sched inference <file.json> [--latency-target SECONDS] [--json]
  energy-sched diagnose <file.json> [--latency-target SECONDS] [--json]
  energy-sched help

Every command is pure and deterministic: the same file gives the same bytes. Output is a table, or canonical JSON with --json.
";

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

fn parse_args(args: &[String]) -> Res<Args> {
    let mut positional = Vec::new();
    let mut flags: Vec<(String, Option<String>)> = Vec::new();
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        if let Some(name) = a.strip_prefix("--") {
            let takes_value = matches!(name, "straggler" | "latency-target");
            if takes_value {
                let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
                flags.push((name.to_string(), Some(v.clone())));
            } else if name == "json" {
                flags.push((name.to_string(), None));
            } else {
                return Err(format!("unknown flag --{name}\n{USAGE}"));
            }
        } else {
            positional.push(a.clone());
        }
    }
    Ok(Args { positional, flags })
}

impl Args {
    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|(n, _)| n == name)
    }

    fn value(&self, name: &str) -> Res<Option<f64>> {
        match self.flags.iter().find(|(n, _)| n == name) {
            None => Ok(None),
            Some((_, v)) => {
                let v = v.as_deref().unwrap_or("");
                v.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .map(Some)
                    .ok_or_else(|| format!("--{name}: expected a positive number, got '{v}'"))
            }
        }
    }

    fn file(&self, cmd: &str) -> Res<String> {
        let path = self.positional.get(1).ok_or_else(|| format!("{cmd}: missing input file\n{USAGE}"))?;
        if self.positional.len() > 2 {
            return Err(format!("{cmd}: unexpected extra argument '{}'", self.positional[2]));
        }
        std::fs::read_to_string(path).map_err(|e| format!("{cmd}: cannot read {path}: {e}"))
    }
}

fn energy_term(e: &Energy) -> T {
    let band = |b: &cost_estimate::Band| obj().with("lo", f(b.lo)).with("p50", f(b.p50)).with("hi", f(b.hi));
    obj().with("kwh", band(&e.kwh)).with("kg_co2e", e.kg_co2e.as_ref().map_or(T::Nb, band)).with(
        "basis",
        s(match e.basis {
            cost_estimate::EnergyBasis::Measured => "measured",
            cost_estimate::EnergyBasis::Modelled => "modelled",
        }),
    )
}

fn plan_term(p: &Plan) -> Res<T> {
    let freqs: Vec<T> = p
        .instructions
        .iter()
        .map(|x| {
            obj()
                .with("stage", i(x.instruction.stage as i64))
                .with("kind", s(x.instruction.kind.label()))
                .with("micro_batch", i(x.instruction.micro_batch as i64))
                .with("freq_mhz", i(x.freq_mhz as i64))
        })
        .collect();
    Ok(obj()
        .with("case", s(p.case.label()))
        .with("t_opt_s", f(p.t_opt_s))
        .with("iteration_time_s", f(p.iteration_time_s))
        .with("compute_energy_j", f(p.compute_energy_j))
        .with("eq4_energy_j", f(p.eq4_energy_j))
        .with("iteration_energy_j", f(p.iteration_energy_j))
        .with("energy_per_iteration", energy_term(&bridge::plan_energy(p, 1, 0.05, None)?))
        .with("frequencies", arr(freqs)))
}

fn cmd_frontier(a: &Args) -> Res<String> {
    let inp = parse_frontier(&a.file("frontier")?)?;
    let straggler = a.value("straggler")?.or(inp.straggler_s);
    let pf = PipelineFrontier::characterise(inp.schedule, inp.micro_batches, inp.stages, inp.p_blocking_w, &PdConfig::default())?;
    let plan = pf.plan_for(straggler)?;
    let bloat = pf.bloat_report(straggler)?;
    let (t_min, t_star) = pf.time_range_s();
    if a.flag("json") {
        let pts: Vec<T> = pf
            .frontier
            .points
            .iter()
            .map(|p| {
                obj()
                    .with("iteration", i(p.iteration as i64))
                    .with("time_s", f(p.time_s))
                    .with("model_cost", f(p.model_cost))
                    .with("cost_change", f(p.cost_change))
            })
            .collect();
        let t = obj()
            .with("stages", i(pf.dag.num_stages as i64))
            .with("microbatches", i(pf.dag.num_micro_batches as i64))
            .with("t_min_s", f(t_min))
            .with("t_star_s", f(t_star))
            .with("straggler_s", straggler.map_or(T::Nb, f))
            .with("frontier", arr(pts))
            .with("plan", plan_term(&plan)?)
            .with(
                "bloat",
                obj()
                    .with("baseline_energy_j", f(bloat.baseline_energy_j))
                    .with("intrinsic_saving_j", f(bloat.intrinsic_saving_j))
                    .with("extrinsic_saving_j", f(bloat.extrinsic_saving_j))
                    .with("optimal_energy_j", f(bloat.optimal_energy_j))
                    .with("saving_fraction", f(bloat.saving_fraction())),
            );
        return Ok(canonical(&t) + "\n");
    }
    let mut out = format!(
        "pipeline: {} stages x {} microbatches, {} instructions; frontier: {} points, T_min {:.4} s .. T* {:.4} s\n",
        pf.dag.num_stages,
        pf.dag.num_micro_batches,
        pf.dag.instructions.len(),
        pf.frontier.points.len(),
        t_min,
        t_star
    );
    out += "iteration  time_s    model_cost   (every point up to 12, then evenly sampled)\n";
    let n = pf.frontier.points.len();
    let step = (n / 12).max(1);
    for (k, p) in pf.frontier.points.iter().enumerate() {
        if k % step == 0 || k == n - 1 {
            out += &format!("{:>9}  {:<8.4}  {:.3}\n", p.iteration, p.time_s, p.model_cost);
        }
    }
    out += &format!(
        "straggler: {}  case: {}  T_opt = {:.4} s\nplan: iteration time {:.4} s, compute energy {:.2} J, Eq.4 {:.2} J, Eq.3 iteration energy {:.2} J\n",
        straggler.map_or("none".to_string(), |t| format!("{t:.4} s")),
        plan.case.label(),
        plan.t_opt_s,
        plan.iteration_time_s,
        plan.compute_energy_j,
        plan.eq4_energy_j,
        plan.iteration_energy_j
    );
    out += &format!(
        "bloat: baseline {:.2} J; intrinsic saving {:.2} J; extrinsic saving {:.2} J; total {:.1}%\n",
        bloat.baseline_energy_j,
        bloat.intrinsic_saving_j,
        bloat.extrinsic_saving_j,
        100.0 * bloat.saving_fraction()
    );
    let mut by_stage: Vec<String> = Vec::new();
    for st in 0..pf.dag.num_stages {
        let fs: Vec<String> = plan
            .instructions
            .iter()
            .filter(|x| x.instruction.stage == st)
            .map(|x| format!("{}{}@{}", x.instruction.kind.label()[..1].to_uppercase(), x.instruction.micro_batch + 1, x.freq_mhz))
            .collect();
        by_stage.push(format!("  stage {st}: {}", fs.join(" ")));
    }
    out += &format!("frequencies (MHz) in execution order:\n{}\n", by_stage.join("\n"));
    Ok(out)
}

fn cmd_carbon(a: &Args) -> Res<String> {
    let inp = parse_carbon(&a.file("carbon")?)?;
    let t0 = inp.history.len();
    let prev0 = *inp.history.last().expect("fit needs history");
    let chase = run_chase(&inp.profile, &inp.cfg, &inp.forecaster, t0, prev0, &inp.trace)?;
    let normal = run_normal(&inp.profile, &inp.cfg, &inp.trace)?;
    let (cut, slower) = compare(&chase, &normal);
    let ce = bridge::chase_energy(&chase, 0.05)?;
    let ne = bridge::chase_energy(&normal, 0.05)?;
    if a.flag("json") {
        let run_t = |r: &crate::carbon::ChaseRun| {
            obj()
                .with("seconds", f(r.total_seconds))
                .with("energy_j", f(r.total_energy_j))
                .with("grams_co2", f(r.total_grams_co2))
                .with("periods", i(r.periods.len() as i64))
        };
        let limits: Vec<T> = chase.periods.iter().map(|p| i(p.limit_w.round() as i64)).collect();
        let t = obj()
            .with("chase", run_t(&chase))
            .with("normal", run_t(&normal))
            .with("carbon_reduction_fraction", f(cut))
            .with("time_increase_fraction", f(slower))
            .with("chase_energy", energy_term(&ce))
            .with("normal_energy", energy_term(&ne))
            .with("power_limits_w", arr(limits));
        return Ok(canonical(&t) + "\n");
    }
    Ok(format!(
        "eta {:.2}, {} periods of {:.0} s\nnormal: {:.2} h, {:.3} kWh, {:.1} gCO2\nchase:  {:.2} h, {:.3} kWh, {:.1} gCO2\ncarbon -{:.1}%  time +{:.1}%   (paper, ResNet-50/A40: -13.6% carbon, +2.5% time; not comparable, different profile and trace)\n",
        inp.cfg.eta,
        chase.periods.len(),
        inp.cfg.period_s,
        normal.total_seconds / 3600.0,
        normal.total_energy_j / 3.6e6,
        normal.total_grams_co2,
        chase.total_seconds / 3600.0,
        chase.total_energy_j / 3.6e6,
        chase.total_grams_co2,
        100.0 * cut,
        100.0 * slower
    ))
}

fn points(inp: &crate::input::InferenceInput) -> Res<Vec<ConfigPoint>> {
    inp.llm_runs.iter().zip(&inp.llm_latency_s).map(|(r, lat)| config_point(r, *lat)).collect()
}

fn config_point(r: &crate::inference::LlmRun, lat: Option<f64>) -> Res<ConfigPoint> {
    bridge::config_from_llm(r, &report_llm(r)?, lat)
}

fn cmd_inference(a: &Args) -> Res<String> {
    let inp = parse_inference(&a.file("inference")?)?;
    let target = a.value("latency-target")?.or(inp.latency_target_s);
    let mut llm = Vec::new();
    for (r, lat) in inp.llm_runs.iter().zip(&inp.llm_latency_s) {
        llm.push((r.clone(), report_llm(r)?, *lat));
    }
    let mut diff = Vec::new();
    for r in &inp.diffusion_runs {
        diff.push((r.clone(), report_diffusion(r)?));
    }
    let pts = points(&inp).unwrap_or_default();
    let rec = match (target, pts.is_empty()) {
        (Some(t), false) => Some(recommend(&pts, t)?),
        _ => None,
    };
    let frontier = if pts.is_empty() { Vec::new() } else { pareto_frontier(&pts)? };
    if a.flag("json") {
        let llm_t: Vec<T> = llm
            .iter()
            .map(|(r, rep, _)| {
                obj()
                    .with("model", s(&r.model))
                    .with("gpu_model", s(&r.gpu_model))
                    .with("num_gpus", i(r.num_gpus as i64))
                    .with("max_batch", i(r.max_batch as i64))
                    .with("energy_per_token_j", f(rep.energy_per_token_j))
                    .with("energy_per_response_j", f(rep.energy_per_response_j))
                    .with("avg_power_w", f(rep.avg_power_w))
                    .with("token_throughput", f(rep.token_throughput))
                    .with("tokens_per_s_per_w", f(rep.tokens_per_s_per_w))
            })
            .collect();
        let diff_t: Vec<T> = diff
            .iter()
            .map(|(r, rep)| {
                obj()
                    .with("model", s(&r.model))
                    .with("energy_per_request_j", f(rep.energy_per_request_j))
                    .with("avg_power_w", f(rep.avg_power_w))
                    .with("requests_per_s_per_w", f(rep.requests_per_s_per_w))
            })
            .collect();
        let mut t = obj()
            .with("llm", arr(llm_t))
            .with("diffusion", arr(diff_t))
            .with("pareto_frontier", arr(frontier.iter().map(|&k| s(&pts[k].label)).collect()));
        if let Some(r) = &rec {
            t = t.with(
                "recommendation",
                obj()
                    .with("chosen", s(&pts[r.chosen].label))
                    .with("min_latency", s(&pts[r.min_latency].label))
                    .with("energy_savings", f(r.energy_savings)),
            );
        }
        return Ok(canonical(&t) + "\n");
    }
    let mut out = String::from("LLM runs (steady state, Eq. 2):\n  model @ gpu bs      J/token   J/response  avg W    tok/s    tok/s/W\n");
    for (r, rep, _) in &llm {
        out += &format!(
            "  {} @ {}x{} bs{:<4} {:<9.4} {:<11.2} {:<8.1} {:<8.1} {:.3}\n",
            r.model,
            r.gpu_model,
            r.num_gpus,
            r.max_batch,
            rep.energy_per_token_j,
            rep.energy_per_response_j,
            rep.avg_power_w,
            rep.token_throughput,
            rep.tokens_per_s_per_w
        );
    }
    for (r, rep) in &diff {
        out += &format!(
            "diffusion {} @ {}x{} batch {}: {:.1} J/request, {:.1} W, {:.4} req/s/W (Eq. 1)\n",
            r.model, r.gpu_model, r.num_gpus, r.batch_size, rep.energy_per_request_j, rep.avg_power_w, rep.requests_per_s_per_w
        );
    }
    if !pts.is_empty() {
        out += &format!(
            "Pareto frontier (latency, J/token): {}\n",
            frontier
                .iter()
                .map(|&k| format!("{} ({:.4} s, {:.4} J)", pts[k].label, pts[k].latency_s, pts[k].energy_per_work_j))
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    if let (Some(r), Some(t)) = (&rec, target) {
        out += &format!(
            "latency target {t} s: choose {} ({:.1}% less energy per token than the fastest configuration {})\n",
            pts[r.chosen].label,
            100.0 * r.energy_savings,
            pts[r.min_latency].label
        );
    }
    Ok(out)
}

fn cmd_diagnose(a: &Args) -> Res<String> {
    let inp = parse_inference(&a.file("diagnose")?)?;
    let target = a.value("latency-target")?.or(inp.latency_target_s);
    let pts = points(&inp)?;
    let d = diagnose(&pts, target, &Thresholds::default())?;
    if a.flag("json") {
        let t = obj()
            .with("limiter", s(d.limiter.label()))
            .with("alpha_j_per_token", f(d.fit.alpha))
            .with("beta_j_batch", f(d.fit.beta))
            .with("r2", f(d.fit.r2))
            .with("gpu_utilisation", f(d.latents.gpu_utilisation))
            .with("static_wastage_fraction", f(d.latents.static_wastage_fraction))
            .with("memory_footprint", d.latents.memory_footprint.map_or(T::Nb, f))
            .with("batch_fill", d.latents.batch_fill.map_or(T::Nb, f))
            .with("headroom_fraction", f(d.headroom_fraction))
            .with("batch_for_5pct_of_plateau", f(d.batch_for_5pct_of_plateau))
            .with("throughput_per_watt", f(d.throughput_per_watt))
            .with("plateau_throughput_per_watt", f(d.plateau_throughput_per_watt))
            .with("notes", arr(d.notes.iter().map(s).collect()));
        return Ok(canonical(&t) + "\n");
    }
    Ok(format!(
        "limiter: {}\nfit e(b) = {:.4} + {:.3}/b J/token (R^2 {:.4}, {} points)\nat batch {}: utilisation {:.2}, static wastage {:.1}% of energy, headroom to plateau {:.1}%\nbatch within 5% of plateau: {:.0}\nthroughput/W: {:.3} now, {:.3} at plateau\n{}\n",
        d.limiter.label(),
        d.fit.alpha,
        d.fit.beta,
        d.fit.r2,
        d.fit.n,
        d.latents.batch_size,
        d.latents.gpu_utilisation,
        100.0 * d.latents.static_wastage_fraction,
        100.0 * d.headroom_fraction,
        d.batch_for_5pct_of_plateau,
        d.throughput_per_watt,
        d.plateau_throughput_per_watt,
        d.notes.join("\n")
    ))
}

/// Runs one command line (without the program name) and returns what to print.
pub fn run(args: &[String]) -> Res<String> {
    let a = parse_args(args)?;
    match a.positional.first().map(String::as_str) {
        None | Some("help") | Some("--help") => Ok(USAGE.to_string()),
        Some("example") => match a.positional.get(1).map(String::as_str) {
            Some("frontier") => Ok(sample::frontier() + "\n"),
            Some("carbon") => Ok(sample::carbon() + "\n"),
            Some("inference") => Ok(sample::inference() + "\n"),
            other => Err(format!("example: expected frontier, carbon or inference, got {other:?}")),
        },
        Some("frontier") => cmd_frontier(&a),
        Some("carbon") => cmd_carbon(&a),
        Some("inference") => cmd_inference(&a),
        Some("diagnose") => cmd_diagnose(&a),
        Some(other) => Err(format!("unknown command '{other}'\n{USAGE}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(x: &[&str]) -> Vec<String> {
        x.iter().map(|s| s.to_string()).collect()
    }

    fn write_sample(kind: &str, name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("energy-sched-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, run(&sv(&["example", kind])).unwrap()).unwrap();
        path.to_string_lossy().to_string()
    }

    #[test]
    fn help_and_unknowns() {
        assert!(run(&[]).unwrap().contains("usage"));
        assert!(run(&sv(&["frobnicate"])).is_err());
        assert!(run(&sv(&["example", "nope"])).is_err());
        assert!(run(&sv(&["frontier"])).unwrap_err().contains("missing input file"));
        assert!(run(&sv(&["frontier", "/nonexistent/x.json"])).unwrap_err().contains("cannot read"));
        assert!(run(&sv(&["frontier", "x", "--bogus"])).is_err());
        assert!(run(&sv(&["frontier", "x", "--straggler"])).is_err());
    }

    #[test]
    fn frontier_table_and_json_are_deterministic() {
        let p = write_sample("frontier", "f.json");
        let a = run(&sv(&["frontier", &p, "--straggler", "5"])).unwrap();
        assert_eq!(a, run(&sv(&["frontier", &p, "--straggler", "5"])).unwrap());
        assert!(a.contains("case:") && a.contains("bloat:") && a.contains("stage 3:"));
        let j = run(&sv(&["frontier", &p, "--json"])).unwrap();
        assert_eq!(j, run(&sv(&["frontier", &p, "--json"])).unwrap());
        assert!(j.starts_with("{\"bloat\":") && j.contains("\"frontier\":["));
        assert!(run(&sv(&["frontier", &p, "--straggler", "-1"])).is_err());
        assert!(run(&sv(&["frontier", &p, "--straggler", "x"])).is_err());
    }

    #[test]
    fn carbon_reduces_carbon_on_the_sample() {
        let p = write_sample("carbon", "c.json");
        let t = run(&sv(&["carbon", &p])).unwrap();
        assert!(t.contains("carbon -") && t.contains("normal:"));
        let j = run(&sv(&["carbon", &p, "--json"])).unwrap();
        assert!(j.contains("\"carbon_reduction_fraction\":"));
        assert!(!j.contains("\"carbon_reduction_fraction\":-"), "sample must save carbon: {j}");
    }

    #[test]
    fn inference_and_diagnose_on_the_sample() {
        let p = write_sample("inference", "i.json");
        let t = run(&sv(&["inference", &p])).unwrap();
        assert!(t.contains("Pareto frontier") && t.contains("diffusion example-diffusion") && t.contains("latency target 0.03"));
        let j = run(&sv(&["inference", &p, "--json", "--latency-target", "0.02"])).unwrap();
        assert!(j.contains("\"recommendation\":"));
        assert!(run(&sv(&["inference", &p, "--latency-target", "0.0001"])).is_err());
        let d = run(&sv(&["diagnose", &p])).unwrap();
        assert!(d.contains("limiter:") && d.contains("fit e(b)"));
        let dj = run(&sv(&["diagnose", &p, "--json"])).unwrap();
        // The sample file carries a 0.03 s target that excludes batch 256 and 512, so the latency target is the limit.
        assert!(dj.contains("\"limiter\":\"latency_constraint\""), "{dj}");
        // Without the file's target (a CLI --latency-target far above every latency) the full KV cache is the limit.
        let free = run(&sv(&["diagnose", &p, "--json", "--latency-target", "10"])).unwrap();
        assert!(free.contains("\"limiter\":\"memory_capacity\""), "{free}");
    }
}
