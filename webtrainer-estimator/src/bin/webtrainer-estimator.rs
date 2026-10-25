//! webtrainer-estimator CLI: estimate, breakdown, calibrate, reconcile, presets. Std only; flags are `--name value`.

use std::path::PathBuf;
use std::sync::Arc;

use cost_estimate::{Estimate, Estimator, Query};
use webtrainer_estimator::calibrate::{fit_and_gate, Calibration, Gate, Measured};
use webtrainer_estimator::comm::Fabric;
use webtrainer_estimator::compute::Gpu;
use webtrainer_estimator::estimator::{Config, DteEstimator};
use webtrainer_estimator::memory::Sharding;
use webtrainer_estimator::model::Arch;
use webtrainer_estimator::reconcile::reconcile;
use webtrainer_estimator::regress::DataSet;
use webtrainer_estimator::Res;

const USAGE: &str = "webtrainer-estimator <command> [flags]
  presets
  estimate   --arch NAME --pp N --mp N --dp N --micro-batch N --micro-batches N --gpu NAME --fabric NAME
             [--steps N] [--sharding zero1] [--no-recompute] [--data-dir DIR --data-gpu PREFIX [--tree-cap N]]
             [--calibration FILE] [--json]
  breakdown  (same flags as estimate) per-stage microsecond table
  calibrate  --records FILE.csv [--holdout 0.3] [--gate v1|v2] [--out FILE]
  reconcile  A.json B.json
data-dir holds upstream-layout `operator/` and `nccl/` folders (see tests/fixtures/dte).";

struct Flags(Vec<(String, String)>);

impl Flags {
    fn parse(args: &[String]) -> Res<(Flags, Vec<String>)> {
        let (mut flags, mut rest, mut i) = (vec![], vec![], 0);
        while i < args.len() {
            if let Some(n) = args[i].strip_prefix("--") {
                if matches!(n, "json" | "no-recompute") {
                    flags.push((n.to_string(), String::new()));
                    i += 1;
                } else {
                    let v = args.get(i + 1).ok_or(format!("flag --{n} needs a value"))?;
                    flags.push((n.to_string(), v.clone()));
                    i += 2;
                }
            } else {
                rest.push(args[i].clone());
                i += 1;
            }
        }
        Ok((Flags(flags), rest))
    }

    fn get(&self, n: &str) -> Option<&str> {
        self.0.iter().rev().find(|(k, _)| k == n).map(|(_, v)| v.as_str())
    }

    fn has(&self, n: &str) -> bool {
        self.get(n).is_some()
    }

    fn need(&self, n: &str) -> Res<&str> {
        self.get(n).ok_or(format!("missing --{n}"))
    }

    fn u64(&self, n: &str) -> Res<u64> {
        self.need(n)?.parse().map_err(|e| format!("--{n}: {e}"))
    }

    fn u64_or(&self, n: &str, d: u64) -> Res<u64> {
        self.get(n).map_or(Ok(d), |v| v.parse().map_err(|e| format!("--{n}: {e}")))
    }
}

fn build(f: &Flags) -> Res<Config> {
    let mut c = Config::new(
        Arch::preset(f.need("arch")?)?,
        f.u64("pp")?,
        f.u64("mp")?,
        f.u64("dp")?,
        f.u64("micro-batch")?,
        f.u64("micro-batches")?,
        Gpu::preset(f.need("gpu")?)?,
        Fabric::preset(f.need("fabric")?)?,
    );
    if let Some(s) = f.get("sharding") {
        c.sharding = Sharding::parse(s)?;
    }
    c.full_recompute = !f.has("no-recompute");
    if let Some(dir) = f.get("data-dir") {
        let d = PathBuf::from(dir);
        c.data =
            Some(Arc::new(DataSet::open(&d.join("operator"), &d.join("nccl"), f.need("data-gpu")?, f.u64_or("tree-cap", 100)? as usize)?));
    }
    if let Some(p) = f.get("calibration") {
        c.calibration = Some(Calibration::parse(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)?);
    }
    Ok(c)
}

fn query(f: &Flags) -> Res<Query> {
    Ok(Query { total_steps: f.get("steps").map(|s| s.parse().map_err(|e| format!("--steps: {e}"))).transpose()?, ..Query::default() })
}

fn band(b: &Option<cost_estimate::Band>, unit: &str) -> String {
    b.map_or("unknown".to_string(), |b| format!("{:.4} [{:.4}, {:.4}] {unit}", b.p50, b.lo, b.hi))
}

fn render(e: &Estimate) -> String {
    let mut s = format!("estimator   {} ({}, {})\n", e.provenance.estimator, e.provenance.method.label(), e.provenance.fidelity.label());
    s += &format!(
        "step_s      {}\ntotal_s     {}\ntokens/s    {}\n",
        band(&e.step_s, "s"),
        band(&e.total_s, "s"),
        band(&e.tokens_per_s, "tok/s")
    );
    s += &format!("mfu         {}\nfeasible    {:?}\n", e.mfu.map_or("unknown".into(), |m| format!("{:.1}%", m * 100.0)), e.feasibility);
    for p in &e.phases {
        s += &format!("  phase {:<8} {:.4} s\n", p.phase.name(), p.seconds);
    }
    if let Some(m) = &e.mem {
        for t in &m.tiers {
            let used: u64 = t.components.iter().map(|c| c.bytes).sum();
            s += &format!(
                "mem {}      {:.1} GB of {} GB\n",
                t.tier,
                used as f64 / 1e9,
                t.capacity_bytes.map_or("?".into(), |c| format!("{:.0}", c as f64 / 1e9))
            );
        }
    }
    if e.tainted() {
        s += &format!("SYNTHETIC inputs: {}\n", e.provenance.synthetic.join(", "));
    }
    for a in &e.provenance.assumptions {
        s += &format!("assumption: {a}\n");
    }
    s
}

fn records_from_csv(text: &str) -> Res<Vec<Measured>> {
    let mut out = vec![];
    for (i, l) in text.lines().enumerate().skip(1).filter(|(_, l)| !l.trim().is_empty()) {
        let c: Vec<&str> = l.split(',').map(str::trim).collect();
        if c.len() != 10 {
            return Err(format!("records line {}: {} columns, expected 10 (id,started_at,group,config,cell,pred_step_s,meas_step_s,pred_mem_hi,meas_mem,baseline_step_s)", i + 1, c.len()));
        }
        let fl = |k: usize, n: &str| c[k].parse::<f64>().map_err(|e| format!("records line {}: {n}: {e}", i + 1));
        let opt_f = |k: usize, n: &str| if c[k].is_empty() { Ok(None) } else { fl(k, n).map(Some) };
        let opt_u = |k: usize, n: &str| {
            if c[k].is_empty() {
                Ok(None)
            } else {
                c[k].parse::<u64>().map(Some).map_err(|e| format!("records line {}: {n}: {e}", i + 1))
            }
        };
        out.push(Measured {
            id: c[0].into(),
            started_at: c[1].parse().map_err(|e| format!("records line {}: started_at: {e}", i + 1))?,
            group: c[2].into(),
            config: c[3].into(),
            cell: c[4].into(),
            pred_step_s: fl(5, "pred_step_s")?,
            meas_step_s: fl(6, "meas_step_s")?,
            pred_mem_hi: opt_u(7, "pred_mem_hi")?,
            meas_mem: opt_u(8, "meas_mem")?,
            baseline_step_s: opt_f(9, "baseline_step_s")?,
        });
    }
    Ok(out)
}

fn run(args: &[String]) -> Res<String> {
    let cmd = args.first().ok_or(USAGE)?.as_str();
    let (f, rest) = Flags::parse(&args[1..])?;
    match cmd {
        "presets" => Ok(format!(
            "arch:   {}\ngpu:    {}\nfabric: {}\n",
            Arch::preset_names().join(", "),
            Gpu::preset_names().join(", "),
            Fabric::preset_names().join(", ")
        )),
        "estimate" => {
            let e = DteEstimator::new(build(&f)?)?.estimate(&query(&f)?)?;
            if f.has("json") {
                e.canonical_json()
            } else {
                Ok(render(&e) + &format!("digest      {}\n", e.digest()?))
            }
        }
        "breakdown" => {
            let est = DteEstimator::new(build(&f)?)?;
            let p = est.predict()?;
            let b = &p.breakdown;
            let mut s = format!(
                "layers per stage {:?}\nstep {:.1} us (pipeline {:.1}, first-stage sync {:.1}, max update {:.1}, bubble {:.1})\n",
                b.layers, b.step_us, b.pipeline_us, b.first_sync_us, b.max_update_us, b.bubble_us
            );
            s += &format!(
                "encoder fwd {:.1} bwd {:.1}; mp_allreduce {:.1}; pp_p2p {:.1}\n",
                b.encoder_fwd, b.encoder_bwd, b.mp_allreduce, b.pp_p2p
            );
            s += "stage      fwd         bwd         dp_allreduce  dp_allgather  optimizer\n";
            for i in 0..b.layers.len() {
                s += &format!(
                    "{i:<5} {:>11.1} {:>11.1} {:>13.1} {:>13.1} {:>11.1}\n",
                    b.stage_fwd[i], b.stage_bwd[i], b.dp_allreduce[i], b.dp_allgather[i], b.optimizer[i]
                );
            }
            s += &format!(
                "regressed: {}\nanalytic fallbacks: {}\n",
                p.regressed.len(),
                if p.fallbacks.is_empty() { "none".to_string() } else { p.fallbacks.join("; ") }
            );
            Ok(s)
        }
        "calibrate" => {
            let text = std::fs::read_to_string(f.need("records")?).map_err(|e| format!("records: {e}"))?;
            let gate = match f.get("gate").unwrap_or("v1") {
                "v1" => Gate::v1(),
                "v2" => Gate::v2(),
                o => return Err(format!("--gate {o}: v1 or v2")),
            };
            let holdout: f64 = f.get("holdout").unwrap_or("0.3").parse().map_err(|e| format!("--holdout: {e}"))?;
            let (cal, reps) = fit_and_gate(&records_from_csv(&text)?, holdout, &gate)?;
            if let Some(o) = f.get("out") {
                std::fs::write(o, cal.canonical()).map_err(|e| format!("{o}: {e}"))?;
            }
            let mut s = format!("calibration {} ({} cells, {} records)\n", cal.id, cal.cells.len(), cal.records.len());
            for r in reps {
                s += &(r.render() + "\n");
            }
            Ok(s)
        }
        "reconcile" => {
            if rest.len() != 2 {
                return Err("reconcile takes two estimate JSON files".into());
            }
            let load = |p: &String| Estimate::from_json(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?);
            let r = reconcile(&load(&rest[0])?, &load(&rest[1])?)?;
            Ok(format!(
                "primary {}\nratio {}\n{}\n{}",
                r.primary,
                r.ratio.map_or("n/a".into(), |x| format!("{x:.3}")),
                r.warning.unwrap_or_else(|| "no disagreement".into()),
                r.estimate.canonical_json()?
            ))
        }
        "help" | "--help" | "-h" => Ok(USAGE.to_string()),
        other => Err(format!("unknown command '{other}'\n{USAGE}")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(s) => print!("{s}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    const BASE: &str = "--arch llemma-7b --pp 4 --mp 2 --dp 2 --micro-batch 4 --micro-batches 8 --gpu a100-80gb --fabric perlmutter-like";

    #[test]
    fn estimate_and_breakdown_run_and_json_is_canonical() {
        let out = run(&a(&format!("estimate {BASE} --steps 10"))).unwrap();
        assert!(out.contains("step_s") && out.contains("SYNTHETIC") && out.contains("digest"));
        let j = run(&a(&format!("estimate {BASE} --json"))).unwrap();
        assert!(Estimate::from_json(&j).is_ok());
        assert!(run(&a(&format!("breakdown {BASE}"))).unwrap().contains("layers per stage [8, 9, 9, 6]"));
        assert!(run(&a("presets")).unwrap().contains("llemma-7b"));
    }

    #[test]
    fn bad_flags_are_errors_with_a_reason() {
        assert!(run(&[]).is_err());
        assert!(run(&a("nope")).unwrap_err().contains("unknown command"));
        assert!(run(&a("estimate --arch llemma-7b")).unwrap_err().contains("missing --pp"));
        assert!(run(&a(&format!("estimate {BASE} --steps x"))).is_err());
        assert!(run(&a("estimate --arch llemma-7b --pp")).unwrap_err().contains("needs a value"));
    }

    #[test]
    fn calibrate_reads_a_records_csv() {
        let mut csv = String::from("id,started_at,group,config,cell,pred_step_s,meas_step_s,pred_mem_hi,meas_mem,baseline_step_s\n");
        for i in 0..60 {
            csv += &format!(
                "r{i},{},j{},c{},cellA,2.0,{},80,60,4.0\n",
                1000 + (i / 2) * 3600,
                i / 2,
                i % 4,
                2.4 * (1.0 + 0.04 * (((i * 7919) % 101) as f64 / 50.0 - 1.0))
            );
        }
        let p = std::env::temp_dir().join(format!("wte-records-{}.csv", std::process::id()));
        std::fs::write(&p, &csv).unwrap();
        let out = run(&a(&format!("calibrate --records {} --holdout 0.4 --gate v1", p.display()))).unwrap();
        assert!(out.contains("cellA") && out.contains("calibration "), "{out}");
        assert!(records_from_csv("h\nonly,three,cols").is_err());
        let _ = std::fs::remove_file(p);
    }
}
