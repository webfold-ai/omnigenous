// SPDX-License-Identifier: Apache-2.0
//! `llm-perf`: command line for the analytical LLM training performance model.
//!
//!   llm-perf <app.json> <exe.json> <sys.json> [--estimate]      one calculation (upstream `calculon llm`)
//!   llm-perf search <app.json> <num_procs> <max_batch> <dtype> <sys.json> [--top N | --all] [--threads K] [--seq S]
//!                   [--flash] [--wan GBPS[,LATENCY_S[,JITTER]] --sync local:H[:overlap] | distro:TOPK:CHUNK[:1bit]]
//!   llm-perf validate                                           the seqsel_fig1 / fig7 / tab5 checks with measured errors
//!   llm-perf params <app.json>                                  parameter count
//!
//! `<app.json>` is an upstream Calculon application file or a HuggingFace llama/gpt2 `config.json`.

use cost_estimate::{Estimator, Query};
use llm_perf_model::estimator::{PerfEstimator, StrategyChoice};
use llm_perf_model::model::ModelSpec;
use llm_perf_model::search::{search, SearchSpace};
use llm_perf_model::strategy::{Strategy, SyncPolicy};
use llm_perf_model::system::{Dtype, NetTier, SystemSpec};
use llm_perf_model::{evaluate, validation};

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn stem(path: &str) -> String {
    std::path::Path::new(path).file_stem().map_or_else(|| path.to_string(), |s| s.to_string_lossy().into_owned())
}

fn load_model(path: &str, seq: u64) -> Result<ModelSpec, String> {
    let text = read(path)?;
    if text.contains("\"model_type\"") {
        ModelSpec::from_hf_config(&text, &stem(path), seq)
    } else {
        let mut m = ModelSpec::from_calculon_json(&text, &stem(path))?;
        if seq > 0 {
            m.seq = seq;
        }
        Ok(m)
    }
}

fn gib(x: f64) -> String {
    format!("{:.2} GiB", x / 1073741824.0)
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn positional(args: &[String]) -> Vec<&String> {
    let takes_value = ["--top", "--threads", "--seq", "--wan", "--sync"];
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
        } else if takes_value.contains(&a.as_str()) {
            skip = true;
        } else if !a.starts_with("--") {
            out.push(a);
        }
    }
    out
}

fn print_stats(m: &ModelSpec, st: &Strategy, s: &llm_perf_model::Stats) {
    println!("model {} ({:.2}B params), {}", m.name, m.num_parameters() as f64 / 1e9, st.summary());
    println!("blocks/proc {}  microbatches {}  binding: {}", s.blocks_per_proc, s.num_microbatches, s.binding());
    for (n, v) in [
        ("fw", s.fw_time),
        ("bw", s.bw_time),
        ("optim", s.optim_time),
        ("recompute", s.recompute_time),
        ("recomm exposed", s.recomm_exposed),
        ("bubble", s.bubble),
        ("tp exposed", s.tp_exposed),
        ("pp exposed", s.pp_exposed),
        ("dp exposed", s.dp_exposed),
        ("offload fw+bw", s.fw_offload_overhead + s.bw_offload_overhead),
        ("vocab terms", s.vocab_time),
        ("wan sync exposed", s.sync_exposed),
    ] {
        if v != 0.0 {
            println!("  {n:18} {v:12.5} s");
        }
    }
    println!(
        "  {:18} {:12.5} s   ({:.1} samples/s, {:.0} tokens/s)",
        "TOTAL",
        s.total_time,
        s.sample_rate,
        s.tokens_per_step / s.total_time
    );
    println!(
        "link time  tp {:.4}  pp {:.4}  dp {:.4}  recomm {:.4}  wan {:.4}",
        s.tp_link, s.pp_link, s.dp_link, s.recomm_link, s.sync_link
    );
    println!(
        "memory tier1 {} of {}  (weights {}, grads {}, optim {}, act {}, ckpt {}, act-grad {}, vocab {}, sync {})",
        gib(s.tier1_req),
        gib(s.tier1_cap),
        gib(s.weight_space),
        gib(s.weight_grad_space),
        gib(s.optimizer_space),
        gib(s.act_space),
        gib(s.act_checkpoint),
        gib(s.act_grad_space),
        gib(s.vocab_mem),
        gib(s.sync_mem)
    );
    if s.tier2_req > 0.0 {
        println!("memory tier2 {} of {}", gib(s.tier2_req), gib(s.tier2_cap));
    }
    println!(
        "efficiency  compute {:.1}%  system {:.1}%  total (MFU) {:.1}%",
        s.compute_efficiency * 100.0,
        s.system_efficiency * 100.0,
        s.total_efficiency * 100.0
    );
}

fn run_one(args: &[String]) -> Result<(), String> {
    let p = positional(args);
    if p.len() != 3 {
        return Err("usage: llm-perf <app.json> <exe.json> <sys.json> [--estimate]".into());
    }
    let m = load_model(p[0], 0)?;
    let st = Strategy::from_json(&read(p[1])?)?;
    let sys = SystemSpec::from_json(&read(p[2])?, &stem(p[2]))?;
    if flag(args, "--estimate") {
        let est = PerfEstimator { model: m, system: sys, choice: StrategyChoice::Fixed(Box::new(st)), calibration: None };
        let e = est.estimate(&Query::default())?;
        println!("{}", e.canonical_json()?);
        return Ok(());
    }
    let s = evaluate(&m, &sys, &st).map_err(|e| e.to_string())?;
    print_stats(&m, &st, &s);
    Ok(())
}

fn parse_sync(spec: &str, wan_net: usize) -> Result<SyncPolicy, String> {
    let parts: Vec<&str> = spec.split(':').collect();
    let num = |i: usize, what: &str| {
        parts
            .get(i)
            .ok_or(format!("--sync {spec}: missing {what}"))
            .and_then(|x| x.parse::<u32>().map_err(|_| format!("--sync {spec}: bad {what}")))
    };
    match parts[0] {
        "local" => Ok(SyncPolicy::LocalSgd { h: num(1, "H")?, wan_net, overlap: parts.get(2) == Some(&"overlap"), sync_bytes: 2.0 }),
        "distro" => {
            Ok(SyncPolicy::Distro { topk: num(1, "TOPK")?, chunk: num(2, "CHUNK")?, quantize_1bit: parts.get(3) == Some(&"1bit"), wan_net })
        }
        o => Err(format!("--sync: '{o}' is not local or distro")),
    }
}

fn run_search(args: &[String]) -> Result<(), String> {
    let p = positional(args);
    if p.len() != 5 {
        return Err("usage: llm-perf search <app.json> <num_procs> <max_batch> <dtype> <sys.json> [--top N | --all] [--threads K] [--seq S] [--flash] [--wan ... --sync ...]".into());
    }
    let seq = opt(args, "--seq").map_or(Ok(0), |x| x.parse::<u64>().map_err(|_| "--seq".to_string()))?;
    let m = load_model(p[0], seq)?;
    let num_procs: u64 = p[1].parse().map_err(|_| "num_procs".to_string())?;
    let max_batch: u64 = p[2].parse().map_err(|_| "max_batch".to_string())?;
    let mut sys = SystemSpec::from_json(&read(p[4])?, &stem(p[4]))?;
    let mut sp = SearchSpace::new(num_procs, max_batch, Dtype::parse(p[3])?);
    if let Some(t) = opt(args, "--threads") {
        sp.threads = t.parse().map_err(|_| "--threads".to_string())?;
    }
    if flag(args, "--flash") {
        sp.flash_attn = vec![true, false];
    }
    if let Some(w) = opt(args, "--wan") {
        let v: Vec<f64> = w.split(',').map(|x| x.parse::<f64>().map_err(|_| format!("--wan {w}"))).collect::<Result<_, _>>()?;
        let id = sys.push_tier(NetTier::wan(v[0], v.get(1).copied().unwrap_or(0.05), 0.9, v.get(2).copied().unwrap_or(0.0))?);
        let spec = opt(args, "--sync").ok_or("--wan needs --sync")?;
        sp.sync = parse_sync(spec, id)?;
    }
    let top = if flag(args, "--all") {
        None
    } else {
        Some(opt(args, "--top").map_or(Ok(1), |x| x.parse::<usize>().map_err(|_| "--top".to_string()))?)
    };
    let out = search(&m, &sys, &sp, top)?;
    let c = &out.counts;
    eprintln!(
        "considered {}  pruned: network {} memory-bound {} time-bound {}  evaluated {}  good {}  bad {}",
        c.considered, c.pruned_network, c.pruned_memory_bound, c.pruned_time_bound, c.evaluated, c.good, c.bad
    );
    if out.results.is_empty() {
        return Err("no acceptable configurations found".into());
    }
    for r in &out.results {
        if top.is_none() {
            println!("{:5} {:12.5} s  tier1 {:>10}  {}", r.rank, r.step_s, gib(r.item.stats.tier1_req), r.item.strategy.summary());
        } else {
            println!("--- rank {} ---", r.rank);
            print_stats(&m, &r.item.strategy, &r.item.stats);
        }
    }
    Ok(())
}

fn run_validate() -> Result<(), String> {
    let rows = validation::run_all()?;
    println!("suite metric         model         mode    published   computed     error");
    for r in &rows {
        println!(
            "{:5} {:13} {:13} {:7} {:10.4} {:10.4} {:+8.2}%{}",
            r.suite,
            r.metric,
            r.model,
            r.mode,
            r.published,
            r.computed,
            r.err_pct,
            r.mem_gib.map_or(String::new(), |g| format!("   tier1 {g:.1} GiB"))
        );
    }
    for suite in ["fig1", "fig7", "tab5"] {
        let s: Vec<_> = rows.iter().filter(|r| r.suite == suite).cloned().collect();
        let (mean, max) = validation::summary(&s);
        println!("{suite}: mean abs error {mean:.2}%  max abs error {max:.2}%  ({} rows)", s.len());
    }
    println!("Targets: arXiv 2205.05198. Upstream Calculon was not executed; these are this port's errors against the paper.");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") => Err("usage: llm-perf <app> <exe> <sys> | search ... | validate | params <app>".to_string()),
        Some("search") => run_search(&args[1..]),
        Some("validate") => run_validate(),
        Some("params") => match args.get(1) {
            Some(p) => load_model(p, 0).map(|m| {
                println!(
                    "{} {} ({:.3}B; calculon formula {})",
                    m.name,
                    m.num_parameters(),
                    m.num_parameters() as f64 / 1e9,
                    m.num_parameters_calculon()
                )
            }),
            None => Err("usage: llm-perf params <app.json>".to_string()),
        },
        Some(_) => run_one(&args),
    };
    if let Err(e) = res {
        eprintln!("llm-perf: {e}");
        std::process::exit(1);
    }
}
